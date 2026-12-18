"""Build the CMU catalogue or expand it with a TMDB archive."""
import argparse
import csv
import gzip
import io
import json
import math
import re
import shutil
import tarfile
import tempfile
import zlib
from collections import defaultdict
from datetime import date
from pathlib import Path
from zipfile import BadZipFile, ZipFile

import httpx

DATA_DIR = Path(__file__).resolve().parent / "data"


data_dir = DATA_DIR / "raw" / "MovieSummaries"
output_path = DATA_DIR / "films_cmu.json"


CMU_URL = "https://www.cs.cmu.edu/~ark/personas/data/MovieSummaries.tar.gz"
IMDB_URL = "https://datasets.imdbws.com/"
TMDB_URL = "https://www.kaggle.com/api/v1/datasets/download/asaniczka/tmdb-movies-dataset-2023-930k-movies"


def download(url, path):
    """Stream one archive and only publish it once it passes format checks."""
    if path.is_file() and path.stat().st_size:
        return
    print(f"Downloading {path.name}...", flush=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        partial = Path(tmp) / path.name
        with httpx.stream("GET", url, follow_redirects=True, timeout=90,
                          headers={"Accept-Encoding": "identity"}) as response:
            response.raise_for_status()
            with partial.open("wb") as out:
                for count, chunk in enumerate(response.iter_raw(chunk_size=1024 * 1024), 1):
                    out.write(chunk)
                    if count % 10 == 0:
                        print(f"  {count} MiB received", flush=True)
        if path.suffix == ".zip":
            with ZipFile(partial) as archive:
                if not any(name.endswith(".csv") for name in archive.namelist()):
                    raise ValueError("Missing TMDB CSV")
        elif path.name.endswith(".tsv.gz"):
            with gzip.open(partial, "rb") as stream:
                if not stream.readline(4096).startswith(b"tconst\t"):
                    raise ValueError("Invalid IMDb table")
                while stream.read(1024 * 1024):
                    pass  # Reading to EOF checks the gzip checksum.
        partial.replace(path)


def fetch_cmu():
    names = ("movie.metadata.tsv", "plot_summaries.txt")
    if all((data_dir / name).is_file() for name in names):
        return
    data_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=data_dir) as tmp:
        archive = Path(tmp) / "MovieSummaries.tar.gz"
        download(CMU_URL, archive)
        with tarfile.open(archive, "r:gz") as source:
            for member in source:
                name = Path(member.name).name
                if name not in names or not member.isfile() or (data_dir / name).exists():
                    continue
                with source.extractfile(member) as stream, (Path(tmp) / name).open("wb") as out:
                    shutil.copyfileobj(stream, out)
                (Path(tmp) / name).replace(data_dir / name)
    if not all((data_dir / name).is_file() for name in names):
        raise ValueError("Missing CMU files")


def save_catalogue(path, records):
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        partial = Path(tmp) / path.name
        partial.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
        partial.replace(path)


def ensure_catalogue():
    """Prepare the rated catalogue once. Keep completed stages for the next launch."""
    expanded = DATA_DIR / "films_expanded.json"
    if expanded.is_file():
        return expanded.name

    print("First-run setup: about 550 MiB from CMU, IMDb and Kaggle for personal use.")
    print("Information courtesy of IMDb (https://www.imdb.com). Used with permission.")
    stage = "CMU"
    try:
        if not output_path.exists():
            fetch_cmu()
        stage = "IMDb"
        for name in ("title.basics.tsv.gz", "title.ratings.tsv.gz"):
            download(IMDB_URL + name, DATA_DIR / "raw" / "IMDb" / name)
        if not output_path.exists():
            stage = "CMU and IMDb matching"
            print("Matching films to IMDb ratings. This can take a few minutes...", flush=True)
            build_cmu()
        stage = "TMDB via Kaggle"
        archive = DATA_DIR / "raw" / "tmdb.zip"
        download(TMDB_URL, archive)
        print("Adding recent films...", flush=True)
        expand(archive)
        return expanded.name
    except (httpx.HTTPError, OSError, EOFError, tarfile.TarError, BadZipFile,
            csv.Error, ValueError, KeyError, zlib.error) as error:
        detail = f"HTTP {error.response.status_code}" if isinstance(error, httpx.HTTPStatusError) else type(error).__name__
        print(f"Setup stopped at {stage} ({detail}). Retrying on the next launch.")
        if stage == "TMDB via Kaggle":
            print("You can also place the Kaggle ZIP at data/raw/tmdb.zip.")
        return output_path.name if output_path.is_file() else None


def load_metadata(path, *, public=False):
    """Look up each film's title and runtime by its Wikipedia ID."""
    metadata = {}
    

    with path.open(encoding="utf-8", newline="") as file:
        rows = csv.reader(file, delimiter="\t", quoting=csv.QUOTE_NONE)

        for row in rows:
            if len(row) < 6:
                continue

            movie_id = row[0]
            title = row[2].strip()

            try:
                runtime = float(row[5])
            except ValueError:
                continue

            if title and math.isfinite(runtime) and runtime > 0:
                metadata[movie_id] = {
                    "title": title,
                    "year": row[3][:4],
                    "runtime_minutes": runtime,
                    "genres": list(json.loads(row[8]).values()) if len(row) > 8 and row[8] else [],
                }

                if public:
                    metadata[movie_id]["wikipedia_id"] = movie_id
                    metadata[movie_id]["revenue"] = int(row[4]) if row[4].isdigit() else 0

    return metadata


def load_films(path, metadata):
    """Join each plot to its film and keep a short opening excerpt."""
    films = []

    with path.open(encoding="utf-8") as file:
        for line in file:
            movie_id, separator, plot = line.partition("\t")
            plot = plot.strip()

            if not separator or movie_id not in metadata or not plot:
                continue

            sentences = re.split(r"(?<=[.!?])\s+", plot, maxsplit=2)
            opening = " ".join(sentences[:2])

            films.append({
                **metadata[movie_id],
                "plot": opening,
            })

    return films


def build_public():
    """Export a shareable subset using only CMU fields, ordered by reported revenue."""
    metadata = load_metadata(data_dir / "movie.metadata.tsv", public=True)
    films = load_films(data_dir / "plot_summaries.txt", metadata)
    selected = {}
    for film in sorted(films, key=lambda f: -f["revenue"]):
        if (film["year"].isdigit() and 1888 <= int(film["year"]) <= 2012
                and film["genres"] and film["revenue"]
                and 60 <= film["runtime_minutes"] <= 360 and len(film["plot"]) >= 60):
            film.pop("revenue")
            selected.setdefault((film["title"].casefold(), film["year"]), film)
        if len(selected) == 4000:
            break
    if len(selected) != 4000:
        raise ValueError(f"Only {len(selected)} eligible movies in this CMU snapshot.")
    path = DATA_DIR / "films_public.json"
    path.write_text(json.dumps(list(selected.values()), ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8")


def title_key(title, year):
    return " ".join(title.casefold().split()), year


def add_imdb_ratings(films):
    """Match exact titles and release years, then join ratings by IMDb ID."""
    imdb_dir = DATA_DIR / "raw" / "IMDb"
    candidates = {
        title_key(film["title"], film["year"]): set()
        for film in films if film["year"].isdigit()
    }

    with gzip.open(imdb_dir / "title.basics.tsv.gz", "rt", encoding="utf-8") as file:
        rows = csv.DictReader(file, delimiter="\t", quoting=csv.QUOTE_NONE)
        for row in rows:
            if row["titleType"] not in {"movie", "short", "tvMovie"}:
                continue
            for title in (row["primaryTitle"], row["originalTitle"]):
                key = title_key(title, row["startYear"])
                if key in candidates:
                    candidates[key].add(row["tconst"])

    unique = {key: next(iter(ids)) for key, ids in candidates.items() if len(ids) == 1}
    wanted = set(unique.values())
    ratings = {}
    with gzip.open(imdb_dir / "title.ratings.tsv.gz", "rt", encoding="utf-8") as file:
        for row in csv.DictReader(file, delimiter="\t"):
            if row["tconst"] in wanted:
                ratings[row["tconst"]] = float(row["averageRating"]), int(row["numVotes"])

    for film in films:
        film_id = unique.get(title_key(film["title"], film["year"]))
        film["imdb_id"] = film_id
        film["imdb_rating"], film["imdb_votes"] = ratings.get(film_id, (None, None))
    rated_count = sum(film["imdb_rating"] is not None for film in films)
    print(f"IMDb ratings available for {rated_count}/{len(films)} films.")


def select_catalogue(films, size=2000):
    # Count each IMDb title once, even when CMU contains alternate titles.
    by_id = {}
    for film in films:
        if film["imdb_rating"] is not None and film["imdb_votes"] > 0:
            by_id.setdefault(film["imdb_id"], film)
    if len(by_id) < size:
        raise ValueError(f"Only {len(by_id)} distinct rated films available; need {size}.")

    mean_rating = sum(f["imdb_rating"] for f in by_id.values()) / len(by_id)
    prior_votes = 10000

    def sort_key(film):
        votes = film["imdb_votes"]
        adjusted = (votes * film["imdb_rating"] + prior_votes * mean_rating) / (votes + prior_votes)
        return (-adjusted, -votes, film["imdb_id"])

    return sorted(by_id.values(), key=sort_key)[:size]


def build_cmu():
    metadata = load_metadata(data_dir / "movie.metadata.tsv")
    films = load_films(data_dir / "plot_summaries.txt", metadata)

    if not films:
        raise ValueError("No films with both a plot and a valid runtime were found.")

    add_imdb_ratings(films)
    catalogue = select_catalogue(films)

    save_catalogue(output_path, catalogue)
    print(f"Saved {len(catalogue)} films to {output_path.name}.")


def imdb_movies():
    """Keep rated theatrical features and use IMDb IDs to avoid title collisions."""
    ratings = {}
    with gzip.open(DATA_DIR / "raw/IMDb/title.ratings.tsv.gz", "rt", encoding="utf-8") as stream:
        next(stream)
        for line in stream:
            key, rating, votes = line.split("\t")
            if int(votes) >= 10000 and float(rating) >= 6:
                ratings[key] = float(rating), int(votes)
    movies = {}
    with gzip.open(DATA_DIR / "raw/IMDb/title.basics.tsv.gz", "rt", encoding="utf-8") as stream:
        for line in stream:
            key, _, rest = line.partition("\t")
            if key not in ratings:
                continue
            kind, title, original, adult, year, _, runtime, tags = rest.split("\t")
            if kind == "movie" and adult == "0" and year.isdigit() and runtime.isdigit():
                movies[key] = (year, title, int(runtime), tags.strip(), *ratings[key])
    return movies


def candidates(archive, movies, base, today):
    seen = {f["imdb_id"] for f in base}
    with ZipFile(archive) as z:
        name, = [n for n in z.namelist() if n.endswith(".csv")]
        with z.open(name) as raw:
            for row in csv.DictReader(io.TextIOWrapper(raw, encoding="utf-8-sig", newline="")):
                key = row["imdb_id"]
                if key in seen or key not in movies:
                    continue
                year, title, runtime, tags, rating, votes = movies[key]
                try:
                    released = date.fromisoformat(row["release_date"])
                except ValueError:
                    continue
                if released > today or abs(released.year - int(year)) > 1 or int(year) > today.year:
                    continue
                genres = [g.strip() for g in row["genres"].split(",") if g.strip()]
                if not genres:
                    genres = [g.replace("Sci-Fi", "Science Fiction") for g in tags.split(",") if g != r"\N"]
                plot = " ".join(row["overview"].split())
                if (row["adult"].lower() != "false" or not 60 <= runtime <= 360
                        or not genres or not title or len(plot) < 60):
                    continue
                # Some TMDB rows were written before release and provide no story.
                placeholders = ("of the same name.", " installment of the ", "in development by ",
                                "set in the marvel cinematic universe", "plot unknown",
                                "plot details are", "the film will follow the continuing story")
                if len(plot) < 150 and any(text in plot.casefold() for text in placeholders):
                    continue
                seen.add(key)
                yield dict(title=title, year=year, runtime_minutes=runtime, genres=genres,
                           plot=plot, imdb_id=key, imdb_rating=rating, imdb_votes=votes,
                           tmdb_id=row["id"], source="TMDB")


def select(pool, count=2000):
    # A tenfold increase in votes is worth one rating point.
    ranked = sorted(pool, key=lambda f: (-(f["imdb_rating"] + math.log10(f["imdb_votes"])),
                                         f["imdb_id"]))
    chosen = {}
    per_year = defaultdict(int)
    for film in ranked:
        year = int(film["year"])
        if year >= 2013 and per_year[year] < 100 and len(chosen) < count:
            chosen[film["imdb_id"]] = film
            per_year[year] += 1
    for film in ranked:
        if len(chosen) == count:
            break
        chosen.setdefault(film["imdb_id"], film)
    return list(chosen.values())


def expand(archive):
    base = json.loads((DATA_DIR / "films_cmu.json").read_text(encoding="utf-8"))
    additions = select(candidates(archive, imdb_movies(), base, date.today()))
    if len(additions) != 2000:
        raise ValueError("Expected 2,000 matching films. Check the input datasets.")
    output = DATA_DIR / "films_expanded.json"
    save_catalogue(output, base + additions)
    print(f"Added {len(additions)} films. Saved {len(base) + len(additions)} to {output.name}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("catalogue", choices=["public", "cmu", "expanded"])
    parser.add_argument("archive", nargs="?", type=Path, help="TMDB movies ZIP for expanded")
    args = parser.parse_args()
    if args.catalogue in {"public", "cmu"}:
        if args.archive:
            parser.error("Only expanded uses the TMDB archive.")
        if args.catalogue == "public":
            build_public()
        else:
            build_cmu()
    elif args.archive:
        expand(args.archive)
    else:
        parser.error("Provide the TMDB ZIP after expanded.")
