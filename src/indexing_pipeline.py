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

def start_indexing_pipeline(file=None):
    """
    Start the Indexing Pipeline
    """
    print(f"Start the Index Pipelien with file: >> {file}")

    # Step 1: Document loading
    doc = load_document(file)

    # Step 2: Chunking
    chunks = split_into_chunks(doc, "PARAGRAPH")
    for i in chunks:
        print(f">>>{i}<<<")

    # Step 3: Embedding

    # Step 4: Store in Vector Database

    # Indexing complete
