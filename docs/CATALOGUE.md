# Film catalogues

Run `python3 semantic_search.py` for the expanded catalogue. The startup message
shows which file was loaded. An explicit `FILM_CATALOGUE` environment variable
takes priority. Use `--local` to see retrieval results without an API request.
The original five-film checks use `films.json` with `--test`.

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
python3 scripts/import_films.py
python3 scripts/expand_catalogue.py /path/to/download.zip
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

## Evaluation

Both evaluation scripts default to the original 2,000-film CMU snapshot.
Compare the same queries using fixed rewrites without calling OpenRouter.

```sh
python3 evaluate_retrieval.py --split all --catalogue cmu
python3 evaluate_retrieval.py --split all --catalogue expanded
```

To evaluate Groq selection as well, use the following command with an
OpenRouter key. This makes billable requests. Checkpoints go into `results/`. Expanded results use the
`rag_expanded_` prefix so the original checkpoints are preserved.

```sh
python3 evaluate_rag.py --split all --catalogue expanded --method hybrid --live --resume
```

The original positive labels only cover films in the smaller catalogue.
A different relevant film will not count as a hit. The ten no-match cases
are excluded from retrieval metrics and scored during live selection.

## Embedding cache

The app and both evaluators share a local NumPy file for each catalogue,
for example `.embedding_cache/films_expanded.npz`. The first story search
builds the file. Later launches load it when the ordered plots, model ID,
revision, sequence length and normalization version match. Changing ratings
or runtimes alone does not require embedding the plots again. Restart the
app after editing a catalogue because it keeps loaded films in memory.

The cache contains a fingerprint and normalized plot vectors. It does not
contain queries or credentials. It is ignored by Git. If you change how plot
vectors are computed, update the version string in `embedding_cache.py`.
The app still loads the model to encode new questions and builds TF-IDF
in memory. No extra command is needed to enable caching.
