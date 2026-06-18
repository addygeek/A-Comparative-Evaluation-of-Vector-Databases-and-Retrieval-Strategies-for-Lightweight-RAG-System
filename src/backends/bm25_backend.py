import numpy as np
from rank_bm25 import BM25Okapi

from src.backends.base import VectorDBBackend


class BM25Backend(VectorDBBackend):
    """
    Pure sparse retrieval using BM25 (Okapi BM25).
    No embeddings, no vector DB — keyword frequency only.
    Used as a sparse baseline to contrast with dense retrieval.
    """

    def __init__(self, docs: list[str]):
        self._docs = docs
        self._bm25: BM25Okapi | None = None

    def build_index(self, embeddings: np.ndarray) -> None:
        # embeddings unused — BM25 works on raw tokens
        tokenized = [doc.lower().split() for doc in self._docs]
        self._bm25 = BM25Okapi(tokenized)

    def query(self, embedding: np.ndarray, k: int, text: str | None = None) -> list[int]:
        tokens = text.lower().split() if text else []
        scores = self._bm25.get_scores(tokens)
        # argsort ascending → reverse → take top-k
        return np.argsort(scores)[::-1][:k].tolist()
