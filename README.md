# What Should I Watch Tonight?

Search 4,000 films by describing a story and setting a runtime limit. Groq selects up to three recommendations from the retrieved films via OpenRouter.

## Run the project

Use Python 3.11 on macOS or Linux and get an [OpenRouter API key](https://openrouter.ai/keys). The app sends your request and shortlisted film details to OpenRouter for selection. API calls may incur charges.

```sh
git clone https://github.com/Davviidh/what-to-watch-tonight.git
cd what-to-watch-tonight
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
python3 main.py
```

Paste your key at the hidden prompt. The app keeps it in memory for this session and skips the prompt if `OPENROUTER_API_KEY` is already set.

**First run:** The app automatically downloads about 550 MiB of source data and builds the 4,000-film catalogue with IMDb ratings and vote counts. Allow several minutes. The first story search also downloads MiniLM and caches the plot embeddings.

**Later runs:** Use the same command, `python3 main.py`. The app reuses `data/films_expanded.json`. If setup fails, rerun the command to retry using completed downloads.

Try “a physicist developing an atomic bomb during World War II” with a 200-minute limit. Enter `q` to quit.

## Data and attribution

The rated catalogue is for personal, non-commercial use. It combines plot excerpts from the [CMU Movie Summary Corpus](https://www.cs.cmu.edu/~ark/personas/) by David Bamman, Brendan O’Connor and Noah A. Smith ([CC BY-SA 3.0 US](https://creativecommons.org/licenses/by-sa/3.0/us/)) with TMDB summaries and IMDb metadata. See [data sources and manual recovery](#data-sources-and-manual-recovery).

## How a story search works

1. Filter by runtime and any recognized genre in requests like “horror movie with teenagers”.
2. Rank eligible plots by TF-IDF keyword similarity and MiniLM embedding similarity.
3. Combine the two rankings with reciprocal rank fusion (RRF). Send up to ten candidates to the model.
4. Validate the returned candidate numbers and show the corresponding catalogue excerpts. An empty selection means no suitable match.

The experimental `--method multi` asks for alternate phrasings and combines semantic rankings. For genre-only requests, the app filters by genre and runtime, prioritizes IMDb scores when available, and sends up to ten candidates to Groq.

## Evaluation

The app uses the 4,000-film catalogue. The 2,000-film intermediate file is retained for benchmark comparisons. The benchmark has 12 development queries and 38 held-out queries. The table combines both groups. A hit means at least one labelled film appears in the stated number of results.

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

Use `python3 evaluation.py rag --catalogue expanded --split all --live --resume` to evaluate Groq selections. This makes billable requests and saves progress in `results/`. Omit `--live` for local Hybrid retrieval only. Both modes default to the expanded catalogue. Add `--live` to the retrieval comparison only if you want paid rewrites instead of the fixed phrases.

## Project guide

| File | Purpose |
|---|---|
| `main.py` | Interactive search, OpenRouter calls and recommendations |
| `retrieval.py` | Catalogue loading, embedding cache, keyword and semantic ranking |
| `evaluation.py` | Compare four search methods or score final recommendations |
| `prepare_data.py` | Download and prepare the rated catalogue |

The app and evaluator reuse plot embeddings in `.embedding_cache/`. Changes to the plots, their order or the model revision trigger a rebuild. Only `python3 main.py --test` uses the five-film fixture.

## Data sources and manual recovery

Information courtesy of IMDb (https://www.imdb.com). Used with permission.

Use these manual steps only if automatic setup fails or you want to rebuild the catalogues. [IMDb’s data terms](https://help.imdb.com/article/imdb/general-information/can-i-use-imdb-data-in-my-software/G5JTRESSHJBBHTGX) restrict redistribution. The rated catalogues stay local.

From the project root, create the input folders.

```sh
mkdir -p data/raw/MovieSummaries data/raw/IMDb
```

| Download | Where to put it |
|---|---|
| [CMU Movie Summary Corpus](https://www.cs.cmu.edu/~ark/personas/) | Extract `movie.metadata.tsv` and `plot_summaries.txt` into `data/raw/MovieSummaries/`. |
| [IMDb non-commercial datasets](https://developer.imdb.com/non-commercial-datasets/) | Save `title.basics.tsv.gz` and `title.ratings.tsv.gz` in `data/raw/IMDb/`. Keep both compressed. |
| [TMDB movie dataset on Kaggle](https://www.kaggle.com/datasets/asaniczka/tmdb-movies-dataset-2023-930k-movies) | Save the downloaded ZIP as `data/raw/tmdb.zip`. Keep it compressed. |

Run these commands in order. The first writes `data/films_cmu.json` with 2,000 films. The second uses it to build `data/films_expanded.json`. Running them again replaces those files.

```sh
python3 prepare_data.py cmu
python3 prepare_data.py expanded data/raw/tmdb.zip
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
