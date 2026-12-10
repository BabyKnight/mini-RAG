# MINI-RAG

目标：实现一个不依赖于LangChain或者LlamaIndex这样的框架，而是使用熟悉的Python库，来揭开RAG的神秘面纱，更加容易理解RAG的工作原理。

> 先做出一个垃圾来!
> Do everything roughly first!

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

> [!NOTE]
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

```
confidence
    HIGH - Magic Number (default)
    MEDIUM - MIME Type
    LOW - File Extension (dev)
```

#### 2. Loader Dispatcher 文件加载器调度器

通过定义不同文件类型和文件的loader的mapping关系来隐藏内部实现，统一对外接口``load_document(file:str)``

```
LOADERS = {
    FileType.TXT: load_txt,
    FileType.PDF: load_pdf,
}
```

#### 3. （Normalized）Document 统一转换成 Document 对象

先实现返回整个文件的内容，对于大文件占内存的问题，后续再考虑生成器等实现方式

### Chunking（文档切分）

#### 1. RAG 常用的chunking方案， 从简单到复杂

| 方案 | 描述 | 优缺点|  状态 |
| :--- | :--- | :---  | :---: |
|  **固定长度切分（Fixed-size chunking）**| 按字符 /token 数量切，常带上重叠（overlap） | - 优点：最简单、稳定<br> - 缺点：容易把句子、语义单元拦腰切断<br> - 适合：原型、快速上线 | ✅ |
|  **按分隔符切分（Delimiter-based）**| 按换行、空行、标题标记 `#`、段落、句号等分割 | - 例如：`\n\n`、`###`、`。`<br> - 优点：尽量保留段落结构<br> - 缺点：文档格式乱的时候不稳定 | ✅ |
|  **递归切分（Recursive character splitting，LangChain 常用）**| 按优先级依次尝试分隔符（先段落，再换行，再句子），直到块大小满足上限 | - 优点：兼顾结构 + 最大块长，是工程里很常用的折中方案 | ✅ |
|  **语义切分（Semantic chunking）**| 用 embedding 计算相邻片段相似度，语义变化大的地方切开 | - 优点：语义连贯性最好<br> - 缺点：开销更高，速度慢 | ⏳ |
|  **基于文档结构切分（Structure-aware chunking）**| 利用 PDF / Markdown / HTML 的原生结构：标题、章节、表格、列表 | - 例如：一个二级标题下属内容作为一个 chunk <br> - 优点：最贴合人类阅读逻辑<br> - 前提：解析器能正确识别标题层级 | ⏳ |
|  **基于 LLM 切分（LLM-based chunking）**| 交给大模型判断在哪里切，输出分段结果 | - 优点：理解上下文<br> - 缺点：成本高、有延迟、有不确定性 | ⏳ |
|  **特殊类型：表格、代码切分**| 特殊类型 | - 表格：尽量保持整张表或单行组不被拆分<br> - 代码：按函数、类分割，不切断语法块 | ⏳ |
|  **句子切分（Sentence splitting）**| 先分句，再把若干连续句子合并成 chunk | - 优点：不会切断句子<br> - 适合对语义完整性要求高的场景 | ⏳ |

简短对比

- Fixed：快、简单，牺牲语义边界

- Recursive：均衡首选

- Structure：文档结构化好时优先

- Semantic / LLM：效果最好，但成本更高

#### 2. Chunking Dispatcher 分片调度器

通过定义不同规则的分片方和实际不同chunker的实现mapping关系，规则和灵活配置，统一对外接口``split_into_chunks(document, chunking_rule)``

默认使用*递归切分（Recursive character splitting，LangChain 常用）*``"RECURSIVE_CHAR": chunk_by_recursive_character_splitting``

```
CHUNK_RULE_MAP = {
    "CHAR_SIZE": chunk_by_char,
    "TOKEN_SIZE": chunk_by_token,
    "PARAGRAPH": chunk_by_paragraph,
    "DELIMITER-BASED": dummy_chunker,
    "RECURSIVE_CHAR": chunk_by_recursive_character_splitting,
    "SEMANTIC": dummy_chunker,
    "STRUCTURE-AWARE": dummy_chunker,
    "LLM-BASED": dummy_chunker,
    "SENTENCE": dummy_chunker,
}
```

> [!TIP]
> 目前预留了以上提到的不同的切片方法，未实现部分暂时放置dummy chunker

#### 3. 递归切分（Recursive character splitting) 的实现

核心思想：按照一组优先级从高到低的分隔符（Separators）尝试切分文本。如果切分出来的片段仍然太大，就继续使用优先级更低的分隔符递归切分，直到满足 Chunk Size 要求。

- 1. Split：把长文本拆成较小的片段。

- 2. Merge：把较小的片段重新组合，尽量填满 Chunk Size，同时保留 Overlap。

#### 4. Chunk Size 和Overlap 的设置

预留Chunk Size 和Overlap 大小的设置，可配置，方便后续测试比较来优化这个参数

```
CONFIG_CHUNK_CHAR_SIZE = 1000
CONFIG_CHUNK_CHAR_OVERLAP = 200
CONFIG_CHUNK_TOKEN_SIZE = 512
CONFIG_CHUNK_TOKEN_OVERLAP = 50
```
