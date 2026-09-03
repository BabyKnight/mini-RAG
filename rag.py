from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer
from sentence_transformers import CrossEncoder
from google import genai
from dotenv import load_dotenv

""" 
Configuration
"""
DATA_DIR = Path("./data")
CHROMA_TYPE = "ephemeral"
CHROMA_DIR = "./chroma_db"

COLLECTION_NAME = "mini_rag"
EMBEDDING_MODEL = "shibing624/text2vec-base-chinese"
CROSS_ENCODER_MODEL = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
GEMINI_MODEL = "gemini-3.6-flash"

TOP_K = 5
RERANK_TOP_K = 3


# ==================================
# 1. Load documents
# ==================================

def load_documents(data_dir):
	documents = []

	for file_path in data_dir.glob("*.txt"):
		text = file_path.read_text(encoding = "utf-8")

		documents.append({
			"source": file_path.name,
			"text": text
			})

	return documents


# ==================================
# 2. chunking
# ==================================

def chunk_text(text):
	#TODO default chunk rule based on paragraph
	chunks = []

	chunks = [chunk for chunk in text.split("\n\n")]

	return chunks

def create_chunks(documents):
	chunks = []
	chunk_id = 0

	for doc in documents:
		text_chunks = chunk_text(doc["text"])

		for chunk in text_chunks:
			chunks.append({
				"id": str(chunk_id),
				"text": chunk,
				"source": doc["source"]
				})

			chunk_id += 1

	return chunks

# ==================================
# 3. Embedding
# ==================================

print("Loading embedding model...")

embedding_model = SentenceTransformer(EMBEDDING_MODEL)


def create_embeddings(chunks):
	texts = [chunk["text"] for chunk in chunks]

	embeddings = embedding_model.encode(
		texts,
		normalize_embeddings = True
	)

	return embeddings.tolist()

# ==================================
# 4. Chromadb
# ==================================

print("Initializing ChromaDB")

# set default chrmoadb type is ephemeral, unless defined as "persistent"
if CHROMA_TYPE == "persistent":
	chroma_client = chromadb.PersistentClient(
    	path=CHROMA_DIR
	)
# elif CHROMA_TYPE is "ephemeral":
else:
	chroma_client = chromadb.EphemeralClient()

collection = chroma_client.get_or_create_collection(
	name = COLLECTION_NAME,
	metadata = { "hnsw:space": "cosine" }
)


def build_vector_database(chunks, embeddings):
	# Avoid duplicate IDs when running the program repeatedly
	existing = collection.get()

	if len(existing["ids"]) > 0:
		collection.delete(ids = existing["ids"])

	collection.add(
		ids = [chunk["id"] for chunk in chunks],
		documents = [chunk["text"] for chunk in chunks],
		embeddings = embeddings,
		metadatas = [
			{"source": chunk["source"]} for chunk in chunks
		]
	)


# ==================================
# 5. Retrieval
# ==================================

def embedding_query(query):
	embeddings = embedding_model.encode(
		query,
		normalize_embeddings = True
	)

	return embeddings.tolist()


def retrieve(query, top_k = TOP_K):
	query_embedding = embedding_query(query)

	results = collection.query(
		query_embeddings = [query_embedding],
		n_results = top_k
	)

	retrieved_chunks = []

	for i in range(len(results["documents"][0])):

		retrieved_chunks.append({
			"text": results["documents"][0][i],
			"source": results["metadatas"][0][i]["source"],
			"distance": results["distances"][0][i]
		})

	return retrieved_chunks

# ==================================
# 6. Reranking
# ==================================

def rerank(query, retrieved_chunks, top_k = RERANK_TOP_K):
	cross_encoder = CrossEncoder(CROSS_ENCODER_MODEL)
	pairs = [(query, chunk["text"]) for chunk in retrieved_chunks]
	scores = cross_encoder.predict(pairs)

	chunk_with_score_list = [(chunk, score) for chunk, score in zip(retrieved_chunks, scores)]
	chunk_with_score_list.sort(key=lambda pair: pair[1], reverse=True)

	return [chunk for chunk, _ in chunk_with_score_list][:top_k]


# ==================================
# 7. Prompt construction
# ==================================

def build_prompt(query, chunks):
	"""
	Build promto with the query and reranked chunks
	"""
	context_parts = []

	for i, chunk in enumerate(chunks):
		context_parts.append(
			f"""
--- Context {i + 1} ---
Source: {chunk["source"]}

{chunk["text"]}
			"""
		)

	context = "\n".join(context_parts)


	prompt = f"""
	你是知识库问答助手,请严格基于下面提供的参考上下文回答用户问题.如果上下文没有相关信息,直接回答“知识库中没有找到相关信息”,不要编造内容.

	[参考上下文]:
	{context}

	[用户问题]:
	{query}

	请输出你的回答:
	"""

	return prompt

# ==================================
# 8. Generate Answer (call cloud/local LLM API)
# ==================================

load_dotenv()
client = genai.Client()

def generate_answer(prompt):
	response = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=prompt
    )

	return response.text

