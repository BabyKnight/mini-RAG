"""
embedder.py
Embedding indexing chunks and Retrieval queries
"""
from sentence_transformers import SentenceTransformer


MODEL_NAME = (
    "sentence-transformers/"
    "paraphrase-multilingual-MiniLM-L12-v2"
)

_model = None


def get_model():
    """
    Get embedding model
    global means the instance can be used repeatly
    model loading takes time and memory, so only load when the 1st time
    """
    global _model

    if _model is None:
        _model = SentenceTransformer(MODEL_NAME)

    return _model


def embed_documents(chunks):
    """
    Convert multiple document chunks into embeddings
    """
    if not chunks:
        return []

    model = get_model()

    texts = [chunk.content for chunk in chunks]

    embeddings = model.encode(
        texts,
        batch_size=32,
        normalize_embeddings=True,
        show_progress_bar=True
    )

    return embeddings.tolist()


def embed_query(query):
    """
    Convert a user query into a embedding
    """
    model = get_model()

    embedding = model.encode(
        query,
        normalize_embeddings=True,
    )

    return embedding.tolist()
