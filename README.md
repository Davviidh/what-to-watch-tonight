# What Should I Watch Tonight?

Search 4,000 films by describing a story and setting a runtime limit. The app automatically downloads the source data and prepares the rated catalogue on first launch.

## Run the project

Use Python 3.11 on macOS or Linux. The first story search downloads MiniLM and caches the plot embeddings. Local mode needs no API key.

```sh
git clone https://github.com/Davviidh/what-to-watch-tonight.git
cd what-to-watch-tonight
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
python3 main.py --local
```

**First run:** Allow several minutes and about 550 MiB of network traffic for CMU, IMDb and TMDB data, plus the MiniLM model. Both `python3 main.py` and `python3 main.py --local` do this automatically. The rated catalogue is for personal, non-commercial use. See the [source terms](#data-sources-and-manual-recovery) below.

**Later runs:** Look for `Loaded 4,000 films from films_expanded.json.` The app reuses that file and skips dataset setup. If setup fails, it uses the completed 2,000-film catalogue or the [bundled 4,000-film catalogue](data/films_public.json) covering 1915–2012. The next launch retries missing stages.

To skip dataset downloads, run `FILM_CATALOGUE=films_public.json python3 main.py --local`. Try “a cowboy toy feels threatened by a space ranger” with a 100-minute limit. Enter `q` to quit.

### Get recommendations from Groq

From the project root, activate the environment and enter your [OpenRouter API key](https://openrouter.ai/keys) when prompted. Skip the key command if you already set it in this terminal. Story recommendations send your request and candidate details to Groq through OpenRouter and may incur charges.

```sh
source .venv/bin/activate
export OPENROUTER_API_KEY="$(python3 -c 'from getpass import getpass; print(getpass("OpenRouter API key: "))')"
python3 main.py
```

## Included data and attribution

The bundled file adapts the [CMU Movie Summary Corpus](https://www.cs.cmu.edu/~ark/personas/) by David Bamman, Brendan O’Connor and Noah A. Smith. It contains Wikipedia plot excerpts and metadata from the corpus. Each record's `wikipedia_id` identifies the source article at `https://en.wikipedia.org/?curid=ID`.

The adapted catalogue is distributed under [Creative Commons Attribution-ShareAlike 3.0 United States](https://creativecommons.org/licenses/by-sa/3.0/us/). The importer filters for feature-length entries with reported revenue, keeps the first two sentences, and selects 4,000 distinct title/year pairs in descending order of reported revenue. To reproduce it from the CMU files described below, run `python3 prepare_data.py public`.

## How a story search works

1. Filter by runtime and any recognized genre in requests like “horror movie with teenagers”.
2. Rank eligible plots by TF-IDF keyword similarity and MiniLM embedding similarity.
3. Combine the two rankings with reciprocal rank fusion (RRF). Send up to ten candidates to the model.
4. Validate the returned candidate numbers and show the corresponding catalogue excerpts. An empty selection means no suitable match.

The experimental `--method multi` asks for alternate phrasings and combines semantic rankings. Genre-only requests use catalogue order, or IMDb ratings and vote counts when available.

## Evaluation

These results use the optional, locally built IMDb-rated catalogues, which differ from the bundled CMU subset. The benchmark has 12 development queries and 38 held-out queries. The table combines both groups. A hit means at least one labelled film appears in the stated number of results.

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
| `prepare_data.py` | Build the public or local rated catalogues |

The app and evaluator reuse plot embeddings in `.embedding_cache/`. Changes to the plots, their order or the model revision trigger a rebuild. Set `FILM_CATALOGUE=films.json` to use the small sample even when the larger files are present.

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
