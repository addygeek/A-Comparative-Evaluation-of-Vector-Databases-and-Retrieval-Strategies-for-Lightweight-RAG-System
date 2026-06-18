import chromadb
import numpy as np

from src.backends.base import VectorDBBackend


class ChromaBackend(VectorDBBackend):
    """
    ChromaDB ephemeral (in-memory) client.
    Developer-friendly; no server required for benchmarking.
    """

    def __init__(self, docs: list[str]):
        self._docs   = docs
        self._client = chromadb.EphemeralClient()  # no disk I/O, no deprecation warning
        self._col    = None

    def build_index(self, embeddings: np.ndarray) -> None:
        self._col = self._client.create_collection("bench")
        self._col.add(
            ids=[str(i) for i in range(len(self._docs))],
            embeddings=embeddings.tolist(),
            documents=self._docs,
        )

    def query(self, embedding: np.ndarray, k: int, text: str | None = None) -> list[int]:
        result = self._col.query(query_embeddings=[embedding.tolist()], n_results=k)
        return [int(x) for x in result["ids"][0]]

    def cleanup(self) -> None:
        if self._col is not None:
            self._client.delete_collection("bench")
            self._col = None
