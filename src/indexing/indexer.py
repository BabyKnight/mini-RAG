"""
indexer.py
Index and store vector into the vector database
"""
import uuid
from vector_store.base import BaseVectorStore


class Indexer:

    def __init__(self, vector_store: BaseVectorStore):
        self.vector_store = vector_store

    def index(self, chunks, embeddings):

        if len(chunks) != len(embeddings):
            raise ValueError(
                "Chunks and embeddings must have the same length"
            )

        if not chunks:
            return 0

        ids = [str(uuid.uuid4()) for _ in chunks]
        # TODO
        metadatas = {"source": None}

        self.vector_store.add(
            ids=ids,
            documents=[chunk.content for chunk in chunks],
            embeddings=embeddings,
            metadatas=[chunk.metadata for chunk in chunks]
        )

        return len(chunks)
