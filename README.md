# What Should I Watch Tonight?

Describe a story, set a runtime limit, and get up to three film recommendations with plot excerpts. Try “a mystery about someone who goes missing on a journey” with a limit of 100 minutes.

## Try the five-film demo

Use Python 3.11 from the project root. The first search downloads the MiniLM model. Local mode shows the closest matches without calling OpenRouter.

```sh
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
python3 semantic_search.py --local
```

For model-assisted recommendations, set `OPENROUTER_API_KEY` in your terminal and run `python3 semantic_search.py`. Story selection sends the query and candidate details to Groq through OpenRouter and may incur charges. Type `q` to quit.

The app loads the largest available catalogue by default. [Build the 2,000- and 4,000-film catalogues](docs/CATALOGUE.md) to reproduce the experiments.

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

These are recorded runs after retrying errors. The original labels only cover the smaller catalogue, so other relevant recommendations can count as misses. [Compare rankings for each query](docs/catalogue_comparison.csv).

```sh
python3 -m unittest discover
python3 semantic_search.py --test
# Requires the expanded catalogue
python3 evaluate_retrieval.py --catalogue expanded --split all
```

## Project guide

- `semantic_search.py`, `ranking.py` and `embedding_cache.py` implement search, fusion and caching.
- `data/` contains the sample and evaluation queries. `scripts/` builds the larger catalogues.
- `evaluate_retrieval.py` compares four search methods. `evaluate_rag.py` also supports live selection.
- `experiments/` preserves the original TF-IDF demo and provider timing experiment. Run them with `python3 -m experiments.tfidf_demo` or `python3 -m experiments.compare_openrouter`. The timing experiment requires the CMU catalogue and makes live requests.
- `tests/` contains offline unit tests. Raw data, generated catalogues, embeddings and run checkpoints stay local.
