import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from src.backends.base import VectorDBBackend


class QdrantBackend(VectorDBBackend):
    """
    Qdrant in-memory client (":memory:").
    Supports filtering and persistent storage in production;
    run in-memory here to keep the benchmark self-contained.
    """

    def __init__(self):
        self._client = QdrantClient(":memory:")

    def build_index(self, embeddings: np.ndarray) -> None:
        dim = embeddings.shape[1]
        self._client.create_collection(
            collection_name="bench",
            vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
        )
        self._client.upsert(
            collection_name="bench",
            points=[
                PointStruct(id=i, vector=embeddings[i].tolist())
                for i in range(len(embeddings))
            ],
        )

    def query(self, embedding: np.ndarray, k: int, text: str | None = None) -> list[int]:
        result = self._client.query_points(
            collection_name="bench",
            query=embedding.tolist(),
            limit=k,
        )
        return [hit.id for hit in result.points]
