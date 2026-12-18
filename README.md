# What Should I Watch Tonight?

Describe a story, set a runtime limit, and get up to three film recommendations with plot excerpts. Try “a mystery about someone who goes missing on a journey” with a limit of 100 minutes.

## Try the five-film demo

Use Python 3.11 from the project root. The first search downloads the MiniLM model. Local mode shows the closest matches without calling OpenRouter.

```sh
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
python3 main.py --local
```

For model-assisted recommendations, set `OPENROUTER_API_KEY` in your terminal and run `python3 main.py`. Story selection sends the query and candidate details to Groq through OpenRouter and may incur charges. Type `q` to quit.

The app loads the largest available catalogue by default. [Build the 2,000- and 4,000-film catalogues](#build-the-catalogues) to reproduce the experiments.

## How a story search works

1. Filter by runtime and any recognized genre in requests like “horror movie with teenagers”.
2. Rank eligible plots by TF-IDF keyword similarity and MiniLM embedding similarity.
3. Combine the two rankings with reciprocal rank fusion (RRF). Send up to ten candidates to the model.
4. Validate the returned candidate numbers and show the corresponding catalogue excerpts. An empty selection means no suitable match.

The experimental `--method multi` asks for alternate phrasings and combines semantic rankings. A genre-only request uses IMDb ratings and vote counts directly.

## Evaluation

The benchmark has 12 development queries and 38 held-out queries. The table combines both groups. A hit means at least one labelled film appears in the stated number of results.

| Catalogue | Hybrid retrieval Hit@10 | Final Hit@3 | Correct refusals |
|---|---:|---:|---:|
| 2,000 films | 38/40 | 38/40 | 10/10 |
| 4,000 films | 34/40 | 34/40 | 10/10 |

These are recorded runs after retrying errors. The original labels only cover the smaller catalogue, so other relevant recommendations can count as misses. [Compare rankings for each query](data/catalogue_comparison.csv).

```sh
python3 -m unittest discover
python3 main.py --test
# Requires the expanded catalogue
python3 evaluation.py retrieval --catalogue expanded --split all
```

Use `python3 evaluation.py rag --catalogue expanded --split all --live --resume` to evaluate Groq selections. This makes billable requests and saves progress in `results/`. Omit `--live` for local Hybrid retrieval only. Both modes default to the CMU catalogue. Add `--live` to the retrieval comparison only if you want paid rewrites instead of the fixed phrases.

## Project guide

| File | Purpose |
|---|---|
| `main.py` | Interactive search, OpenRouter calls and recommendations |
| `retrieval.py` | Catalogue loading, embedding cache, keyword and semantic ranking |
| `evaluation.py` | Compare four search methods or score final recommendations |
| `prepare_data.py` | Build the two larger catalogues |

The app and evaluator reuse plot embeddings in `.embedding_cache/`. Changes to the plots, their order or the model revision trigger a rebuild. Set `FILM_CATALOGUE=films.json` to use the small sample even when the larger files are present.

## Build the catalogues

Run commands from the project root. The sample in `data/films.json` works on its own.
For the full evaluation, place the following source files under `data/raw/`.

- [CMU Movie Summary Corpus](https://www.cs.cmu.edu/~ark/personas/) supplies
  `MovieSummaries/movie.metadata.tsv` and `MovieSummaries/plot_summaries.txt`.
- [IMDb non-commercial datasets](https://developer.imdb.com/non-commercial-datasets/)
  supply `IMDb/title.basics.tsv.gz` and `IMDb/title.ratings.tsv.gz`. Keep these compressed.

Build `data/films_cmu.json` first. To add another 2,000 films, pass the downloaded
[TMDB movie dataset ZIP](https://www.kaggle.com/datasets/asaniczka/tmdb-movies-dataset-2023-930k-movies)
to the second command. These commands replace their respective local catalogues.

```sh
python3 prepare_data.py cmu
python3 prepare_data.py expanded /path/to/download.zip
```

The importer preserves the original films, then joins new TMDB summaries to IMDb
records by ID. IMDb supplies the title, year, runtime, rating and vote count.
TMDB supplies genres with an IMDb fallback. Some summaries are early descriptions
and coverage varies by release year. Source snapshots change, so future imports
can give different results.

New films need at least 10,000 votes, a rating of 6 or higher, a 60–360 minute
runtime, genres and a summary. Within each year from 2013 onward the first
100 eligible films get priority. Remaining slots go to the strongest candidates
from any year. Both steps rank by IMDb rating plus log10(vote count).
This is a catalogue selection heuristic, separate from search ranking.
