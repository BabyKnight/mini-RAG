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
from retrieval.retriever import Retriever, build_context
from vector_store.chroma_store import ChromaStore
from reranking.reranker import rerank
from prompt.prompt_builder import build_prompt
from generator.gemini_llm import GeminiLLM


CONFIG_RETRIEVAL_TOP_K = 5
CONFIG_RERANKING_TOP_N = 5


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
    vector_store = ChromaStore()
    reteiever = Retriever(vector_store)

    search_result = reteiever.search(query_embedding, CONFIG_RETRIEVAL_TOP_K)

	# Step 4. Reranking
    ranked_results = rerank(
        query=query,
        results=search_result,
        top_n=CONFIG_RERANKING_TOP_N
    )

    # Step 4.1 Build context
    # remove other fields but only keep "content" in retrieval result / reranking result
    context = build_context(ranked_results)

	# Step 5. Prompt Construction
    prompt = build_prompt(query=query, context=context)

	# Step 6. LLM Generation
    llm = GeminiLLM()
    answer = llm.generate(prompt)

    llm.close()

	# Step 7. Response

	# Step 8. Evaluation
