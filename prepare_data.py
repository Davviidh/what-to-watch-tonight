"""Build the CMU catalogue or expand it with a TMDB archive."""
import argparse
import csv
import gzip
import io
import json
import math
import re
from collections import defaultdict
from datetime import date
from pathlib import Path
from zipfile import ZipFile

DATA_DIR = Path(__file__).resolve().parent / "data"


data_dir = DATA_DIR / "raw" / "MovieSummaries"
output_path = DATA_DIR / "films_cmu.json"


def load_metadata(path):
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
        raise SystemExit("No films with both a plot and a valid runtime were found.")

    add_imdb_ratings(films)
    catalogue = select_catalogue(films)

    output_path.write_text(
        json.dumps(catalogue, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(f"Found {len(films):,} films with a plot and runtime.")
    print(f"Saved {len(catalogue)} films to {output_path.name}.")
    print("\nFirst imported film:")
    print(json.dumps(catalogue[0], ensure_ascii=False, indent=2))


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
    if not additions:
        raise SystemExit("No matching films found. Check the input datasets.")
    output = DATA_DIR / "films_expanded.json"
    output.write_text(json.dumps(base + additions, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Added {len(additions)} films. Saved {len(base) + len(additions)} to {output.name}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("catalogue", choices=["cmu", "expanded"])
    parser.add_argument("archive", nargs="?", type=Path, help="TMDB movies ZIP for expanded")
    args = parser.parse_args()
    if args.catalogue == "cmu":
        if args.archive:
            parser.error("Only expanded uses the TMDB archive.")
        build_cmu()
    elif args.archive:
        expand(args.archive)
    else:
        parser.error("Provide the TMDB ZIP after expanded.")
