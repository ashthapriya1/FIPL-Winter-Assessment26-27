"""Find internal evidence using BM25, local embeddings and rank fusion."""

import logging
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Plus

from .config import HISTORICAL_TICKETS_PATH, MODULE_NOTES_DIR, RETRIEVAL_INDEX_PATH
from .knowledge_base import load_knowledge_base
from .retrieval_cache import read_cache, write_cache

DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_MODEL_REVISION = "c9745ed1d9f207416be6d2e6f8de32d1f16199bf"
DEFAULT_TOP_K = 5
RRF_CONSTANT = 60
MODULE_HINT_BOOST = 0.02
INDEX_VERSION = 1

LOGGER = logging.getLogger(__name__)
TOKEN_PATTERN = re.compile(r"\w+(?:[-.]\w+)*")


@dataclass(frozen=True)
class Evidence:
    """A ranked internal source with a bounded relevance score."""

    id: str
    source_type: str
    relevance: float
    text: str
    metadata: dict


def tokenize(text: str) -> list[str]:
    """Keep hyphenated, dotted and underscore-separated identifiers whole."""
    return TOKEN_PATTERN.findall(text.casefold())


def _load_embedding_model(name: str, revision: str | None):
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(name, revision=revision, device="cpu")


def _encode(model, texts: list[str]) -> np.ndarray:
    vectors = np.asarray(
        model.encode(texts, convert_to_numpy=True, show_progress_bar=False),
        dtype=np.float32,
    )
    if vectors.ndim != 2 or vectors.shape[0] != len(texts) or not vectors.shape[1]:
        raise ValueError("Embedding model returned an unexpected array shape")
    lengths = np.linalg.norm(vectors, axis=1, keepdims=True)
    if not np.all(np.isfinite(lengths) & (lengths > 0)):
        raise ValueError("Embedding model returned zero or non-finite vectors")
    return vectors / lengths


class HybridRetriever:
    """Build or reopen a local index, then reuse it across ticket searches."""

    def __init__(
        self,
        tickets_path: str | Path = HISTORICAL_TICKETS_PATH,
        *,
        notes_dir: str | Path = MODULE_NOTES_DIR,
        index_path: str | Path = RETRIEVAL_INDEX_PATH,
        model_name: str = DEFAULT_MODEL,
        model_revision: str | None = None,
        exact_match_boost: float = 0.4,
    ) -> None:
        if not 0 <= exact_match_boost <= 1:
            raise ValueError("exact_match_boost must be between 0 and 1")
        self.exact_match_boost = exact_match_boost
        self.index_path = Path(index_path)
        self._sources, fingerprint = load_knowledge_base(tickets_path, notes_dir)
        self.source_count = len(self._sources)
        # Including the ID also ensures empty notes have a searchable token.
        corpus = [tokenize(f"{source.id} {source.text}") for source in self._sources]
        self._source_tokens = [set(tokens) for tokens in corpus]
        self._keywords = BM25Plus(corpus)
        self._error_codes = [
            self._identifiers(source.metadata["error_codes"]) for source in self._sources
        ]
        self._config_keys = [
            self._identifiers(source.metadata["config_keys"]) for source in self._sources
        ]

        if model_revision is None and model_name == DEFAULT_MODEL:
            model_revision = DEFAULT_MODEL_REVISION
        manifest = {
            "version": INDEX_VERSION,
            "source_fingerprint": fingerprint,
            "model_name": model_name,
            "model_revision": model_revision,
        }
        cached = read_cache(self.index_path, manifest, self.source_count)
        has_cached_vectors = cached is not None and cached.shape[1] > 0
        self.mode = "hybrid"
        self.degraded_reason = None
        self._model = None
        self._vectors = cached if has_cached_vectors else None

        try:
            self._model = _load_embedding_model(model_name, model_revision)
            if not has_cached_vectors:
                self._vectors = _encode(self._model, [source.text for source in self._sources])
        except Exception as error:
            # Model libraries use different exception types for imports, downloads and inference.
            self._use_keywords_only(error)

        if has_cached_vectors or (cached is not None and self._vectors is None):
            self.index_status = "reused"
        else:
            self.index_status = "rebuilt" if self.index_path.exists() else "built"
            vectors = self._vectors
            if vectors is None:
                vectors = np.empty((self.source_count, 0), dtype=np.float32)
            write_cache(self.index_path, manifest, vectors)

    @staticmethod
    def _identifiers(values: tuple[str, ...]) -> set[str]:
        return {value.strip().casefold() for value in values if value.strip()}

    def _use_keywords_only(self, error: Exception) -> None:
        self.mode = "keyword-only"
        self.degraded_reason = f"{type(error).__name__}: {error}"
        self._model = None
        self._vectors = None
        LOGGER.warning("Degraded retrieval mode: keyword-only (%s)", self.degraded_reason)

    def _keyword_ranking(self, tokens: set[str]) -> list[int]:
        scores = self._keywords.get_scores(sorted(tokens))
        # BM25+ adds a baseline even to nonmatches. Rank only actual token overlaps.
        matches = [
            i for i, source_tokens in enumerate(self._source_tokens) if tokens & source_tokens
        ]
        return sorted(matches, key=lambda i: (-scores[i], self._sources[i].id))

    def _semantic_ranking(self, query: str) -> list[int]:
        if self._model is None or self._vectors is None:
            return []
        try:
            vector = _encode(self._model, [query])[0]
            if vector.size != self._vectors.shape[1]:
                raise ValueError("Query embedding dimension differs from the saved index")
        except Exception as error:
            self._use_keywords_only(error)
            return []
        # For normalized vectors, the dot product is cosine similarity.
        similarities = self._vectors @ vector
        matches = np.flatnonzero(similarities > 0).tolist()
        return sorted(matches, key=lambda i: (-similarities[i], self._sources[i].id))

    def search(
        self, query: str, *, top_k: int = DEFAULT_TOP_K, portal_module: str | None = None
    ) -> list[Evidence]:
        """Rank sources for a query, optionally using a soft portal module hint."""
        if top_k < 1:
            raise ValueError("top_k must be at least 1")
        tokens = set(tokenize(query))
        if not tokens:
            return []

        rankings = [self._keyword_ranking(tokens), self._semantic_ranking(query)]
        branch_count = 2 if self.mode == "hybrid" else 1
        scores: dict[int, float] = defaultdict(float)
        for ranking in rankings:
            for rank, i in enumerate(ranking, start=1):
                scores[i] += (RRF_CONSTANT + 1) / (RRF_CONSTANT + rank) / branch_count

        module_hint = (portal_module or "").strip().casefold()
        for i in scores:
            if tokens & self._error_codes[i]:
                scores[i] += self.exact_match_boost
            if tokens & self._config_keys[i]:
                scores[i] += self.exact_match_boost
            module = self._sources[i].metadata["module"]
            if module_hint and module and module_hint == module.casefold():
                scores[i] += MODULE_HINT_BOOST

        best = sorted(scores, key=lambda i: (-scores[i], self._sources[i].id))[:top_k]
        max_score = 1 + 2 * self.exact_match_boost + MODULE_HINT_BOOST
        evidence = []
        for i in best:
            source = self._sources[i]
            evidence.append(
                Evidence(
                    source.id, source.source_type, scores[i] / max_score,
                    source.text, dict(source.metadata),
                )
            )
        return evidence
