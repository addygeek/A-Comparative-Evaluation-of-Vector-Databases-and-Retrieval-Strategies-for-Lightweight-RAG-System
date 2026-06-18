import numpy as np
from sentence_transformers import SentenceTransformer
from src.config import EMBEDDING_MODEL

_model = None


def _get_model() -> SentenceTransformer:
    global _model
    if _model is None:
        _model = SentenceTransformer(EMBEDDING_MODEL)
    return _model


def embed(texts: list[str], show_progress: bool = True) -> np.ndarray:
    """Encode texts to float32 embeddings of shape (len(texts), 384)."""
    return _get_model().encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=show_progress,
    ).astype("float32")
