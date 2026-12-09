# MINI-RAG

目标：实现一个不依赖于LangChain或者LlamaIndex这样的框架，而是使用熟悉的Python库，来揭开RAG的神秘面纱，更加容易理解RAG的工作原理。

## RAG

*Retrieval-Augmented Generation* (**RAG**) is a hybrid approach that combines information retrieval with generative models. By incorporating external knowledge, it enhances the performance of language models, improving accuracy and factual correctness.

## 基本实现步骤：

- Document Loading（文档加载）

- Cleaning & Preprocessing（数据清洗）

- Chunking（文档切分）

- Embedding（向量化）

- Indexing & Storage（索引和存储）

- User Query（用户问题）

- Query Processing & Embedding

- Retrieval（检索）

- Reranking（重新排序）

- Prompt Construction（构造 Prompt）

- LLM Generation（生成答案）

- Response（返回结果）

- Evaluation（评估）

## 学习步骤

| 学习步骤 | 关键内容 | 目标 | 状态 |

| :--- | :--- | :--- | :---: |

| ***v1 基础版*** 最小可运行 RAG | Document Loader → Chunking → Embedding → Vector Search → LLM | 理解完整数据流。 | 🚧 |

| ***v2 增强版*** Advanced RAG | 增加 Metadata、Hybrid Search、Reranking、Query Rewrite、Evaluation。 | 提高检索准确率。 | ⏳ |

| ***v3 工程版*** Production RAG | 增加 FastAPI、异步任务、增量索引、权限管理、日志监控、Docker。 | 能够部署并服务真实用户。 | ⏳ |

