"""Merge popular features from a TMDB CSV archive with the frozen CMU benchmark."""
import argparse
import csv
import gzip
import io
import json
import math
from collections import defaultdict
from datetime import date
from pathlib import Path
from zipfile import ZipFile

DATA_DIR = Path(__file__).resolve().parents[1] / "data"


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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Kaggle TMDB movies ZIP")
    args = parser.parse_args()
    base = json.loads((DATA_DIR / "films_cmu.json").read_text(encoding="utf-8"))
    additions = select(candidates(args.archive, imdb_movies(), base, date.today()))
    if not additions:
        raise SystemExit("No matching films found. Check the input datasets.")
    output = DATA_DIR / "films_expanded.json"
    output.write_text(json.dumps(base + additions, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Added {len(additions)} films. Saved {len(base) + len(additions)} to {output.name}.")


if __name__ == "__main__":
    main()
