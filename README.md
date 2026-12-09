# MINI-RAG

目标：实现一个不依赖于LangChain或者LlamaIndex这样的框架，而是使用熟悉的Python库，来揭开RAG的神秘面纱，更加容易理解RAG的工作原理。

## 学习步骤

| 学习步骤 | 关键内容 | 目标 | 状态 |
| :--- | :--- | :--- | :---: |
| ***v1 基础版*** 最小可运行 RAG | Document Loader → Chunking → Embedding → Vector Search → LLM | 理解完整数据流。 | 🚧 |
| ***v2 增强版*** Advanced RAG | 增加 Metadata、Hybrid Search、Reranking、Query Rewrite、Evaluation。 | 提高检索准确率。 | ⏳ |
| ***v3 工程版*** Production RAG | 增加 FastAPI、异步任务、增量索引、权限管理、日志监控、Docker。 | 能够部署并服务真实用户。 | ⏳ |

## RAG

*Retrieval-Augmented Generation* (**RAG 检索增强生成**) is a hybrid approach that combines information retrieval with generative models. By incorporating external knowledge, it enhances the performance of language models, improving accuracy and factual correctness.

一个完整的 RAG 系统，可以拆成两个主要流程：

1. 离线流程（Indexing Pipeline）：把文档处理成可以检索的知识库。

2. 在线流程（Retrieval & Generation Pipeline）：用户提问时，检索相关知识并交给 LLM 生成答案。

## 基本实现步骤：

### Indexing Pipeline（知识库构建）

- Document Loading（文档加载）

- Cleaning & Preprocessing（数据清洗）

- Chunking（文档切分）

- Embedding（向量化）

- Indexing & Storage（索引和存储）

### Retrieval & Generation Pipeline (用户提问)

- User Query（用户问题）

- Query Processing & Embedding

- Retrieval（检索）

- Reranking（重新排序）

- Prompt Construction（构造 Prompt）

- LLM Generation（生成答案）

- Response（返回结果）

- Evaluation（评估）

### Document Loading（文档加载）

> 目标： 要把不同来源的数据读取出来。

例如：

| 数据来源 | 处理方式 |
| :---     | :---     |
| Plain Text File(e.g txt) | built-in open() |
| PDF | PyMuPDF、PDFPlumber |
| Word | python-docx |
| PPT/PPTX | python-pptx |
| CSV | csv lib、pandas |
| Markdown | Markdown Parser |
| HTML | BeautifulSoup |
| Jira | Jira REST API |
| MYSQL | SQL 查询 |
| Linux Source Code | 文件读取、代码解析 |
| Image | Tesseract、Marker、MinerU 等 OCR |

> [!注意]
> RAG 的输入不一定是 PDF。企业 RAG 很多时候需要处理数据库、日志、API 和代码仓库。

#### 1. File Type Detection 文件类型识别

常用的文件类型识别方式：

| 方法 | 原理 | 可靠性 |
| :--- | :--- | :---   |
| 文件扩展名 | .pdf、.txt、.docx | 低 |
| MIME Type | 根据文件内容或上传时提供的 MIME 类型判断 | 中 |
| Magic Number |  检查文件头部的二进制特征| 高|

**最终方案：多层文件类型识别机制（Multi-layer File Type Detection）**

重要设计原则：不同的文件格式可以使用不同的 Loader，但 Loader 最终应该输出统一的数据结构。

``
confidence
    HIGH - Magic Number (default)
    MEDIUM - MIME Type
    LOW - File Extension (dev)
``

#### 2. Loader Dispatcher 文件加载器调度器

#### 3. （Normalized）Document 统一转换成 Document 对象




