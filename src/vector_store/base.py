"""
base.py
Abstract interface, since we don't want the indexer depends on ChromaDB directly
We can use FAISS、Qdrant or Milvus，Indexer in the future, and should't change the interface
"""
from abc import ABC, abstractmethod

class BaseVectorStore(ABC):

    @abstractmethod
    def add(self, ids, documents, embeddings, metadatas):
        pass


    @abstractmethod
    def search(self, query_embedding, top_k=5):
        pass


    @abstractmethod
    def delete(self, ids):
        pass
