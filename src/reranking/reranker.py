"""
reranker.py
Main functions for reranking by using cross-encoder model
"""
from sentence_transformers import CrossEncoder


MODEL_NAME = "BAAI/bge-reranker-v2-m3"

_model = None


def get_model():
    """
    Get cross-encoder model
    global means the instance can be used repeatly
    model loading takes time and memory, so only load when the 1st time
    """
    global _model

    if _model is None:
        _model = CrossEncoder(MODEL_NAME)

    return _model


def rerank(query, results, top_n=5):

    documents = results["documents"][0]
    metadatas = results["metadatas"][0]
    ids = results["ids"][0]

    # Create Query-Document pairs
    pairs = [(query, document) for document in documents]

    # Calculate relevance scores
    model = get_model()
    scores = model.predict(pairs)

    # Combine documents and scores
    ranked_results = []

    for i, score in enumerate(scores):
        ranked_results.append({
            "id": ids[i],
            "content": documents[i],
            "metadata": metadatas[i],
            "score": float(score)
        })

    # Sort by relevance score (descending)
    ranked_results.sort(
        key=lambda x: x["score"],
        reverse=True
    )

    return ranked_results[:top_n]
