import csv
import gzip
import json
import math
import re
from pathlib import Path


catalogue_dir = Path(__file__).resolve().parents[1] / "data"
data_dir = catalogue_dir / "raw" / "MovieSummaries"
output_path = catalogue_dir / "films_cmu.json"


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
    imdb_dir = catalogue_dir / "raw" / "IMDb"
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


def main():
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


if __name__ == "__main__":
    main()