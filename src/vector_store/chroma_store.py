"""
vector_store.py
"""
import chromadb
from .base import BaseVectorStore


class ChromaStore(BaseVectorStore):

    def __init__(
        self,
        persist_directory="data/chroma_db",
        collection_name="rag_documents"
    ):
        # initial dbclient
        self.client = chromadb.PersistentClient(
            path=persist_directory
        )

        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"}
        )

    def add(self, ids, documents, embeddings, metadatas):
        """
        using upsert instead of add
        1. when id exist: update
        2. when id doesn't exist: insert a new
        """
        self.collection.upsert(
            ids=ids,
            documents=documents,
            embeddings=embeddings,
            metadatas=metadatas
        )

    def search(self, query_embedding, top_k=5):
        return self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            include=[
            "documents",
            "metadatas",
            "distances"
            ]
        )

    def delete(self, ids):
        self.collection.delete(ids)
