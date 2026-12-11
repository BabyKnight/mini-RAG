"""
indexing_pipeline.py
The main workflow for the indexing pipeline
1. Document loading
2. Cleaning & Preprocessing
3. Chunking
4. Embedding
4. Indexing & Storage
"""
from document_loading.loader import load_document
from chunking.chunker import split_into_chunks
from embedding.embedder import embed_documents
from indexing.indexer import Indexer 
from vector_store.chroma_store import ChromaStore

def start_indexing_pipeline(file=None):
    """
    Start the Indexing Pipeline
    """
    print(f"Start the Index Pipelien with file: >> {file}")

    # Step 1: Document loading
    doc = load_document(file)

    # Step 2: Chunking
    chunks = split_into_chunks(doc, "PARAGRAPH")

    # Step 3: Embedding
    embeddings = embed_documents(chunks)

    # Step 4: Store in Vector Database
    vector_store = ChromaStore()
    indexer = Indexer(vector_store)

    indexed_count = indexer.index(
        chunks=chunks,
        embeddings=embeddings
    )

    # Indexing complete
    print(f"Index complete. total [{indexed_count}] index count")
    return indexed_count
