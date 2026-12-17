"""Read and write the local embedding cache as a single NumPy archive."""

import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import BadZipFile

import numpy as np


def read_cache(path: Path, manifest: dict, source_count: int) -> np.ndarray | None:
    """Return matching vectors, or an empty-width matrix for a keyword-only cache."""
    try:
        with np.load(path, allow_pickle=False) as archive:
            if json.loads(archive["manifest"].item()) != manifest:
                return None
            vectors = archive["vectors"]
    except (FileNotFoundError, ValueError, KeyError, EOFError, BadZipFile, TypeError):
        return None
    if (
        vectors.ndim != 2
        or vectors.shape[0] != source_count
        or vectors.dtype != np.float32
    ):
        return None
    if vectors.shape[1] and not np.allclose(np.linalg.norm(vectors, axis=1), 1.0):
        return None
    return vectors


def write_cache(path: Path, manifest: dict, vectors: np.ndarray) -> None:
    """Replace the old index only after the new archive is complete."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=".npz", delete=False) as temporary:
        temporary_path = Path(temporary.name)
    try:
        with temporary_path.open("wb") as destination:
            np.savez_compressed(
                destination, manifest=json.dumps(manifest, sort_keys=True), vectors=vectors
            )
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)
