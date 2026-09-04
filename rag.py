from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer
from sentence_transformers import CrossEncoder
from google import genai
from dotenv import load_dotenv

"""
Configuration
"""
DATA_DIR = "./data"
CHUNK_RULE = "default"
CHROMA_TYPE = "ephemeral"
CHROMA_DIR = "./chroma_db"

COLLECTION_NAME = "mini_rag"
EMBEDDING_MODEL = "shibing624/text2vec-base-chinese"
CROSS_ENCODER_MODEL = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
GEMINI_MODEL = "gemini-3.6-flash"

TOP_K = 5
RERANK_TOP_K = 3


# Loader

class DocumentLoader:

    def __init__(self, data_dir):
        self.data_dir = Path(data_dir)

    def load(self):

        documents = []

        # TODO support *.txt first, add Markdown(*.md), PDF(*.pdf) and Word(*.docx)
        for file_path in self.data_dir.glob("*.txt"):
            text = file_path.read_text(
                encoding="utf-8"
            )

            documents.append({
                "source": file_path.name,
                "text": text
                })

        return documents


# Chunker

class Chunker:

    def __init__(self, chunk_rule):
        # setup chunk size and overlap if needed
        self.chunk_rule = chunk_rule

        if self.chunk_rule == "size":
            # TODO to be configered
            self.chunk_size = 500
            self.chunk_overlap = 100

    def split_by_paragraph(self, text):

        chunks = []

        chunks = [chunk for chunk in text.split("\n\n")]

        return chunks

    def split_by_size(self, text):

        chunks = []

        start = 0
        while start < len(text):
            end = start + self.chunk_size
            chunks.append(text[start:end])
            start += (self.chunk_size - self.chunk_overlap)

        return chunks

    def split(self, text):

        if self.chunk_rule == "size":
            return self.split_by_size(text)

        if self.chunk_rule in ("default", "paragraph"):
            return self.split_by_paragraph(text)
        else:
            return self.split_by_paragraph(text)

    def create_chunks(self, documents):
        chunks = []
        chunk_id = 0

        for doc in documents:
            text_chunks = self.split(doc["text"])

            for chunk in text_chunks:
                chunks.append({
                    "id": str(chunk_id),
                    "text": chunk,
                    "source": doc["source"]
                    })

                chunk_id += 1

        return chunks


# Embedder

class Embedder:

    def __init__(self, model_name):
        self.model = SentenceTransformer(model_name)

    def embed_documents(self, texts):
        embeddings = self.model.encode(
            texts,
            normalize_embeddings=True
        )

        return embeddings.tolist()

    def embed_query(self, query):
        embeddings = self.model.encode(
            query,
            normalize_embeddings=True
        )

        return embeddings.tolist()


# Vector Store

class VectorStore:

    def __init__(self, collection_name, client_type, db_path=None):
        if client_type == "persistent":
            client = chromadb.PersistentClient(
                path=db_path
            )
        else:
            client = chromadb.EphemeralClient()

        self.collection = client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"}
        )

    def add(self, chunks, embeddings):

        self.collection.add(
            ids=[chunk["id"] for chunk in chunks],
            documents=[chunk["text"] for chunk in chunks],
            embeddings=embeddings,
            metadatas=[
                {"source": chunk["source"]} for chunk in chunks
            ]
        )

    def search(self, query_embedding, top_k):
        return self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k
        )


# Retriever

class Retriever:

    def __init__(self, embedder, vector_store):
        self.embedder = embedder
        self.vector_store = vector_store

    def retrieve(self, query, top_k=10):
        query_embedding = self.embedder.embed_query(query)

        results = self.vector_store.search(query_embedding, top_k)

        retrieved_chunks = []

        for i in range(len(results["documents"][0])):

            retrieved_chunks.append({
                "text": results["documents"][0][i],
                "source": results["metadatas"][0][i]["source"],
                "distance": results["distances"][0][i]
            })

        return retrieved_chunks


# Reranker

class Reranker:

    def __init__(self, model_name):
        self.cross_encoder = CrossEncoder(model_name)

    def rerank(self, query, retrieved_chunks, top_k=3):

        pairs = [(query, chunk["text"]) for chunk in retrieved_chunks]
        scores = self.cross_encoder.predict(pairs)

        chunk_with_score_list = [(chunk, score) for chunk, score in zip(retrieved_chunks, scores)]
        chunk_with_score_list.sort(key=lambda pair: pair[1], reverse=True)

        return [chunk for chunk, _ in chunk_with_score_list][:top_k]


# Prompt Builder

class PromptBuilder:

    def build(self, query, chunks):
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


# Generator

class Generator:

    def __init__(self, model_name, api_key=None):
        load_dotenv()
        self.client = genai.Client()
        self.model_name = model_name

    def generate(self, prompt):
        response = self.client.models.generate_content(
            model=self.model_name,
            contents=prompt
        )

        return response.text


# RAG Pipeline (init, ingest, ask)

class RAGPipeline:

    def __init__(self, loader, chunker, embedder, vector_store, retriever, reranker, prompt_builder, generator):
        self.loader = loader
        self.chunker = chunker
        self.embedder = embedder
        self.vector_store = vector_store
        self.retriever = retriever
        self.reranker = reranker
        self.prompt_builder = prompt_builder
        self.generator = generator

    def ingest(self):
        # 1. Loading documents
        documents = self.loader.load()

        # 2. Chunking
        chunks = self.chunker.create_chunks(documents)

        texts = [chunk["text"] for chunk in chunks]

        # 3. Embedding
        embeddings = self.embedder.embed_documents(texts)

        # 4. Vector Store
        self.vector_store.add(chunks, embeddings)

        print(f"Ingested {len(documents)} documents and {len(chunks)} chunks")

    def ask(self, query):
        # 1. Retrieval
        chunks = self.retriever.retrieve(query)

        # 2. Reranking
        chunks = self.reranker.rerank(query, chunks)

        # 3. Prompt
        prompt = self.prompt_builder.build(query, chunks)

        # 4. Generation
        answer = self.generator.generate(prompt)

        return {
            "answer": answer,
            "source": chunks,
            "prompt": prompt
        }


def create_rag():
    loader = DocumentLoader(DATA_DIR)

    chunker = Chunker(CHUNK_RULE)

    embedder = Embedder(EMBEDDING_MODEL)

    vector_store = VectorStore(CHROMA_TYPE, COLLECTION_NAME)

    retriever = Retriever(embedder, vector_store)

    reranker = Reranker(CROSS_ENCODER_MODEL)

    prompt_builder = PromptBuilder()

    generator = Generator(GEMINI_MODEL)

    return RAGPipeline(loader, chunker, embedder, vector_store, retriever, reranker, prompt_builder, generator)


def main():

    rag = create_rag()

    rag.ingest()

    query = "What are the documents talking about？"

    result = rag.ask(query)

    print(result["answer"])
    # print(result)


if __name__ == "__main__":
    main()
