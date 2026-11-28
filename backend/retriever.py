"""
backend/retriever.py
Hybrid Retrieval: FAISS (dense) + BM25 (sparse)
"""

import logging
import numpy as np
import faiss
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
from backend.utils import tokenize_for_bm25
from typing import Optional

logger = logging.getLogger(__name__)

# Model is loaded once and shared
_EMBED_MODEL: Optional[SentenceTransformer] = None
EMBED_MODEL_NAME = "all-MiniLM-L6-v2"


def get_embed_model() -> SentenceTransformer:
    """Lazy-load the embedding model (cached globally)."""
    global _EMBED_MODEL
    if _EMBED_MODEL is None:
        logger.info(f"Loading embedding model: {EMBED_MODEL_NAME}")
        _EMBED_MODEL = SentenceTransformer(EMBED_MODEL_NAME)
    return _EMBED_MODEL


class HybridRetriever:
    """
    Combines FAISS (semantic) and BM25 (keyword) retrieval.

    Scores are independently normalised to [0, 1] and then blended:
        final_score = alpha * faiss_score + (1 - alpha) * bm25_score

    alpha = 1.0  →  pure FAISS
    alpha = 0.0  →  pure BM25
    alpha = 0.5  →  equal blend (default)
    """

    def __init__(self, chunks: list[dict]):
        """
        Args:
            chunks: Output of utils.chunk_transcript()
                    [{'text', 'start', 'end', 'chunk_id'}, ...]
        """
        self.chunks = chunks
        self.texts = [c["text"] for c in chunks]
        self._build_faiss()
        self._build_bm25()

    # ─── Index Construction ────────────────────────────────────────────────────

    def _build_faiss(self) -> None:
        """Encode all chunks and build a flat L2 FAISS index."""
        model = get_embed_model()
        logger.info(f"Encoding {len(self.texts)} chunks with {EMBED_MODEL_NAME}…")
        embeddings = model.encode(
            self.texts,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,  # cosine via dot-product
        ).astype("float32")

        dim = embeddings.shape[1]
        # Inner-product on L2-normalised vectors = cosine similarity
        self.faiss_index = faiss.IndexFlatIP(dim)
        self.faiss_index.add(embeddings)
        self.embeddings = embeddings
        logger.info(f"FAISS index built: {self.faiss_index.ntotal} vectors, dim={dim}")

    def _build_bm25(self) -> None:
        """Tokenise all chunks and build a BM25Okapi index."""
        logger.info("Building BM25 index…")
        tokenized = [tokenize_for_bm25(t) for t in self.texts]
        # Guard against empty vocab
        tokenized = [t if t else ["<empty>"] for t in tokenized]
        self.bm25 = BM25Okapi(tokenized)
        self.bm25_tokenized = tokenized
        logger.info("BM25 index built.")

    # ─── Retrieval ─────────────────────────────────────────────────────────────

    def retrieve(
        self,
        query: str,
        top_k: int = 3,
        alpha: float = 0.5,
        candidate_multiplier: int = 3,
    ) -> list[dict]:
        """
        Retrieve top-k chunks using hybrid scoring.

        Steps:
          1. Over-fetch candidates (top_k * candidate_multiplier) from each index.
          2. Union candidate sets.
          3. Score every candidate with both FAISS and BM25.
          4. Normalise scores independently to [0, 1].
          5. Blend with alpha weight.
          6. Return top-k by combined score.

        Returns:
            List of dicts with keys:
                text, start, end, chunk_id, faiss_score, bm25_score, score
        """
        if not query.strip():
            raise ValueError("Query cannot be empty.")

        n_candidates = min(top_k * candidate_multiplier, len(self.chunks))

        # ── FAISS candidates ──────────────────────────────────────────────────
        model = get_embed_model()
        q_emb = model.encode(
            [query],
            convert_to_numpy=True,
            normalize_embeddings=True,
        ).astype("float32")

        faiss_distances, faiss_indices = self.faiss_index.search(q_emb, n_candidates)
        faiss_distances = faiss_distances[0]   # shape: (n_candidates,)
        faiss_indices   = faiss_indices[0]

        # ── BM25 candidates ───────────────────────────────────────────────────
        q_tokens = tokenize_for_bm25(query) or [query.lower()]
        bm25_scores_all = self.bm25.get_scores(q_tokens)
        top_bm25_indices = np.argsort(bm25_scores_all)[::-1][:n_candidates]

        # ── Union of candidate indices ────────────────────────────────────────
        candidate_set = set(faiss_indices.tolist()) | set(top_bm25_indices.tolist())
        # Remove invalid indices (-1 from FAISS if index is smaller than k)
        candidate_set = {i for i in candidate_set if 0 <= i < len(self.chunks)}

        if not candidate_set:
            logger.warning("No candidates found.")
            return []

        # ── Collect raw scores for all candidates ─────────────────────────────
        faiss_score_map = dict(zip(faiss_indices.tolist(), faiss_distances.tolist()))
        candidate_scores = []

        for idx in candidate_set:
            fs = float(faiss_score_map.get(idx, 0.0))
            bs = float(bm25_scores_all[idx])
            candidate_scores.append((idx, fs, bs))

        # ── Normalise each score dimension to [0, 1] ──────────────────────────
        def _norm(arr: np.ndarray) -> np.ndarray:
            lo, hi = arr.min(), arr.max()
            if hi - lo < 1e-9:
                return np.ones_like(arr)
            return (arr - lo) / (hi - lo)

        idxs   = np.array([c[0] for c in candidate_scores], dtype=int)
        f_raw  = np.array([c[1] for c in candidate_scores], dtype=float)
        b_raw  = np.array([c[2] for c in candidate_scores], dtype=float)

        f_norm = _norm(f_raw)
        b_norm = _norm(b_raw)
        combined = alpha * f_norm + (1 - alpha) * b_norm

        # ── Sort and return top-k ─────────────────────────────────────────────
        order = np.argsort(combined)[::-1][:top_k]
        results = []
        for rank, o in enumerate(order):
            chunk = self.chunks[idxs[o]].copy()
            chunk["faiss_score"] = round(float(f_norm[o]), 4)
            chunk["bm25_score"]  = round(float(b_norm[o]), 4)
            chunk["score"]       = round(float(combined[o]), 4)
            chunk["rank"]        = rank + 1
            results.append(chunk)

        logger.debug(f"Retrieved {len(results)} chunks | alpha={alpha} | top_k={top_k}")
        for r in results:
            logger.debug(
                f"  Rank {r['rank']}: chunk_id={r['chunk_id']} "
                f"score={r['score']} (faiss={r['faiss_score']}, bm25={r['bm25_score']}) "
                f"start={r['start']:.1f}s"
            )
        return results