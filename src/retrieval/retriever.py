"""
retriever.py
Basic method to retrieve from Vector Store
"""
from vector_store.base import BaseVectorStore


CONFIG_RETRIEVAL_TOP_K = 5

class Retriever:

    def __init__(self, vector_sotre):
        self.vector_store = vector_sotre

    def search(self, query_embedding, top_k = CONFIG_RETRIEVAL_TOP_K):
        """
        Search from vector store by embedded query
        """
        return self.vector_store.search(
            query_embedding=query_embedding,
            top_k=top_k
        )

def build_context(results):
    """
    build context based on retrieval result / reranking result
    """

    context = "\n\n".join(result["content"] for result in results)

    return context
