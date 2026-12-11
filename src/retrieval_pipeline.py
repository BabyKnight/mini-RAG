"""
retrieval_pipeline.py
The main workflow for the retrieval pipeline
1. User Query
2. Query Processing & Embedding
3. Retrieval
4. Reranking
5. Prompt Construction
6. LLM Generation
7. Response
8. Evaluation
"""
from query_processing.query_processor import process_query
from embedding.embedder import embed_query


def start_retrieval_pipeline(query=None):
    """
    Start the retrieval pipeline
    """
    print(f"Start Retrieval Pipeline with query: {query}")

	# Step 1. User Query
    # query pass from the main entry point, currently through cli

	# Step 2. Query Processing & Embedding
    query = process_query(query)
    query_embedding = embed_query(query)

	# Step 3. Retrieval

	# Step 4. Reranking

	# Step 5. Prompt Construction

	# Step 6. LLM Generation

	# Step 7. Response

	# Step 8. Evaluation
