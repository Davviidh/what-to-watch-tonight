"""Persist one normalized embedding matrix per film catalogue."""
import hashlib
import json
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
