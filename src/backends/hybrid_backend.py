import numpy as np
import faiss
from rank_bm25 import BM25Okapi

from src.backends.base import VectorDBBackend


class HybridBackend(VectorDBBackend):
    """
    Hybrid retrieval: dense (FAISS flat L2) + sparse (BM25) fused via
    Reciprocal Rank Fusion (RRF).

    RRF formula:  score(d) = 1/(rrf_k + rank_dense(d))
                           + 1/(rrf_k + rank_sparse(d))

    rrf_k=60 is the standard value from Cormack et al. (2009).
    A larger candidate pool (k * CANDIDATE_FACTOR) is retrieved from each
    side before fusion so neither signal gets cut off too early.
    """

    CANDIDATE_FACTOR = 10  # retrieve k*10 candidates from each side before RRF

    def __init__(self, docs: list[str], rrf_k: int = 60):
        self._docs       = docs
        self._rrf_k      = rrf_k
        self._faiss_idx: faiss.IndexFlatL2 | None = None
        self._bm25:       BM25Okapi | None        = None

    def build_index(self, embeddings: np.ndarray) -> None:
        # ── dense ────────────────────────────────────────────────────
        dim = embeddings.shape[1]
        self._faiss_idx = faiss.IndexFlatL2(dim)
        self._faiss_idx.add(embeddings)

        # ── sparse ───────────────────────────────────────────────────
        tokenized   = [doc.lower().split() for doc in self._docs]
        self._bm25  = BM25Okapi(tokenized)

    def query(self, embedding: np.ndarray, k: int, text: str | None = None) -> list[int]:
        n = min(k * self.CANDIDATE_FACTOR, len(self._docs))

        # ── dense candidates ─────────────────────────────────────────
        _, dense_ids = self._faiss_idx.search(embedding.reshape(1, -1), n)
        dense_rank   = {int(idx): rank for rank, idx in enumerate(dense_ids[0])}

        # ── sparse candidates ─────────────────────────────────────────
        tokens       = text.lower().split() if text else []
        bm25_scores  = self._bm25.get_scores(tokens)
        sparse_ids   = np.argsort(bm25_scores)[::-1][:n].tolist()
        sparse_rank  = {idx: rank for rank, idx in enumerate(sparse_ids)}

        # ── RRF fusion ────────────────────────────────────────────────
        all_ids = set(dense_ids[0].tolist()) | set(sparse_ids)
        rrf = {
            doc_id: (
                1.0 / (self._rrf_k + dense_rank.get(doc_id,  n)) +
                1.0 / (self._rrf_k + sparse_rank.get(doc_id, n))
            )
            for doc_id in all_ids
        }

        return sorted(rrf, key=rrf.__getitem__, reverse=True)[:k]
