"""Load catalogues, cache plot vectors and rank films."""
import hashlib
import json
import os
from functools import cache
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import BadZipFile

import numpy as np

MODEL = "sentence-transformers/all-MiniLM-L6-v2"
REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
CACHE_DIR = Path(__file__).resolve().parent / ".embedding_cache"


def plot_vectors(model, plots, path):
    # The order matters: vector i must describe film i.
    inputs = [MODEL, REVISION, "normalized-v1", model.max_seq_length, plots]
    signature = hashlib.sha256(json.dumps(inputs, ensure_ascii=False).encode("utf-8")).hexdigest()
    dimension = getattr(model, "get_embedding_dimension", None) or model.get_sentence_embedding_dimension
    shape = (len(plots), dimension())

    try:
        with np.load(path, allow_pickle=False) as saved:
            if saved["signature"].item() == signature:
                vectors = saved["vectors"]
                if vectors.shape == shape and vectors.dtype == np.float32 and np.isfinite(vectors).all():
                    print(f"Loaded {len(plots):,} cached plot embeddings.")
                    return vectors
    except (OSError, ValueError, EOFError, KeyError, BadZipFile, TypeError):
        # A missing or damaged file can always be rebuilt from the plots.
        pass

    print(f"Building {len(plots):,} plot embeddings...", flush=True)
    vectors = model.encode(plots, normalize_embeddings=True, convert_to_numpy=True)
    temporary = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        # Publish only a complete file, even if two searches start together.
        with NamedTemporaryFile(dir=path.parent, delete=False) as file:
            temporary = Path(file.name)
            np.savez(file, signature=signature, vectors=vectors)
        temporary.replace(path)
        print(f"Saved plot embeddings to {path.name}.")
    except OSError as error:
        print(f"Using embeddings in memory. Could not save cache: {error}")
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink(missing_ok=True)
    return vectors


def load_index(catalogue_path, plots):
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(MODEL, revision=REVISION)
    path = CACHE_DIR / f"{catalogue_path.stem}.npz"
    return model, plot_vectors(model, plots, path)


DATA_DIR = Path(__file__).resolve().parent / "data"
default_catalogue = next(name for name in ("films_expanded.json", "films_cmu.json", "films_public.json", "films.json")
                         if (DATA_DIR / name).exists())
catalogue_name = os.environ.get("FILM_CATALOGUE", default_catalogue)
catalogue_path = DATA_DIR / catalogue_name
films = json.loads(catalogue_path.read_text(encoding="utf-8"))

@cache
def story_index():
    return load_index(catalogue_path, [film["plot"] for film in films])


def use_catalogue(name):
    """Switch datasets between evaluation runs without retaining stale rankings."""
    global films, known_genres, catalogue_name, catalogue_path
    if name == catalogue_name:
        return
    path = DATA_DIR / name
    films = json.loads(path.read_text(encoding="utf-8"))
    catalogue_name, catalogue_path = name, path
    known_genres = {g.casefold() for film in films for g in film.get("genres", [])}
    story_index.cache_clear()
    keyword_index.cache_clear()


known_genres = {
    genre.casefold()
    for film in films
    for genre in film.get("genres", [])
}


def reciprocal_rank_fusion(rankings, k=60):
    """Add one reciprocal-rank contribution per film in each ranked list."""
    fused = {}
    for ranking in rankings:
        for rank, index in enumerate(ranking, start=1):
            fused[index] = fused.get(index, 0.0) + 1 / (k + rank)
    return fused


# Filter eligible films and rank them by plot similarity.
def retrieve(query, time_limit, top_k, *, rewrite=None):
    # Example: "horror movie with teenagers"
    # Genre filter: "horror". Text to search for: "teenagers".
    prefix, separator, description = query.casefold().partition(" movie with ")
    required_genre = None
    story = query

    if separator and prefix.strip() in known_genres and description.strip():
        required_genre = prefix.strip()
        story = description.strip()

    eligible_indices = []

    for index, film in enumerate(films):
        if film["runtime_minutes"] >= time_limit:
            continue

        if required_genre:
            genres = [genre.casefold() for genre in film.get("genres", [])]
            if required_genre not in genres:
                continue

        eligible_indices.append(index)

    if not eligible_indices:
        return []

    if rewrite is not None:
        rewrites = rewrite(story)
        print(f"Original story: {story}")
        for phrase in rewrites:
            print(f"Rewrite: {phrase}")
        if not rewrites:
            print("No usable rewrites. Searching the original story only.")

    model, plot_vectors = story_index()
    if rewrite is None:
        ranked = rank_hybrid(model, plot_vectors, eligible_indices, story, top_k)
    else:
        ranked = rank_stories(model, plot_vectors, eligible_indices, story, rewrites, top_k)
    return [(score, films[i]) for score, i in ranked]


def rank_stories(model, plot_vectors, eligible_indices, story, rewrites, top_k):
    """Return score and catalogue index pairs for the app and evaluation."""
    vectors = model.encode([story, *rewrites], normalize_embeddings=True)
    similarities = vectors @ plot_vectors[eligible_indices].T

    # Keep catalogue indices as film identities across all ranked lists.
    rankings = []
    for scores in similarities:
        positions = (-scores).argsort(kind="stable")[:max(20, top_k)]
        rankings.append([eligible_indices[pos] for pos in positions])

    if not rewrites:
        original_scores = dict(zip(eligible_indices, similarities[0]))
        return [(original_scores[i], i) for i in rankings[0][:top_k]]

    fused = reciprocal_rank_fusion(rankings)
    best = sorted(fused, key=fused.get, reverse=True)[:top_k]
    return [(fused[i], i) for i in best]


@cache
def keyword_index():
    from sklearn.feature_extraction.text import TfidfVectorizer

    vectorizer = TfidfVectorizer(stop_words="english")
    return vectorizer, vectorizer.fit_transform([film["plot"] for film in films])


def rank_hybrid(model, vectors, eligible, story, top_k):
    """Fuse the same two top-20 rankings as evaluation.py."""
    vectorizer, sparse = keyword_index()
    scores = (sparse @ vectorizer.transform([story]).T).toarray().ravel()
    words = sorted((i for i in eligible if scores[i] > 0), key=scores.__getitem__, reverse=True)
    semantic = rank_stories(model, vectors, eligible, story, [], 20)
    fused = reciprocal_rank_fusion([words[:20], [i for _, i in semantic]])
    return [(fused[i], i) for i in sorted(fused, key=fused.get, reverse=True)[:top_k]]
