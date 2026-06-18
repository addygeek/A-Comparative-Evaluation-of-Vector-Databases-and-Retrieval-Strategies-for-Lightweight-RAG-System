import faiss
import numpy as np

from src.backends.base import VectorDBBackend


class FAISSBackend(VectorDBBackend):
    """
    Flat L2 index — exact nearest-neighbour search, fully in-memory.
    No persistence, no filtering; fastest baseline.
    """

    def __init__(self):
        self.index: faiss.IndexFlatL2 | None = None

    def build_index(self, embeddings: np.ndarray) -> None:
        dim = embeddings.shape[1]
        self.index = faiss.IndexFlatL2(dim)
        self.index.add(embeddings)

    def query(self, embedding: np.ndarray, k: int, text: str | None = None) -> list[int]:
        _, indices = self.index.search(embedding.reshape(1, -1), k)
        return indices[0].tolist()
