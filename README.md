# MINI-RAG

目标：实现一个不依赖于LangChain或者LlamaIndex这样的框架，而是使用熟悉的Python库，来揭开RAG的神秘面纱，更加容易理解RAG的工作原理。

> 先做出一个垃圾来!
> Do everything roughly first!

## 学习步骤

| 学习步骤 | 关键内容 | 目标 | 状态 |
| :--- | :--- | :--- | :---: |
| ***v1 基础版*** 最小可运行 RAG | Document Loader → Chunking → Embedding → Vector Search → LLM | 理解完整数据流。 | ✅ |
| ***v2 增强版*** Advanced RAG | 增加 Metadata、Hybrid Search、Reranking、Query Rewrite、Evaluation。 | 提高检索准确率。 | 🚧  |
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

- Query Processing & Embedding (问题处理和向量化)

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

### Embedding（向量化）

什么是Enbedding?

在 RAG 系统中，Embedding（向量嵌入）就是把文本转换成一组数字，也就是 Vector（向量），让计算机能够通过数学计算理解文本之间的语义相似程度。


> [!NOTE]
> Indexing 和 Retrieval 使用的是同一个 Embedding Model。

#### Embedding Model 怎么实现？

不需要自己从零训练一个 Embedding Model。

实际开发中，通常直接使用已经训练好的开源模型。

常见的选择：

| 模型 | 特点 | 状态 |
|  --- |  --- | :---: |
| paraphrase-multilingual-MiniLM-L12-v2 | 多语言、轻量，适合入门 | ✅ |
| BAAI/bge-small-zh-v1.5 | 中文语义检索 | ⏳ |
| BAAI/bge-m3 | 多语言，支持多种检索方式 | ⏳ |

#### Embedding Model的选择

第一版先使用：`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`

它输出的是 384 维向量。

**原因**：

- 支持中文和英文。

- 模型相对轻量。

- 可以在本地运行。

- 不需要调用付费 API。

- 可以直接通过 Python 调用。

#### paraphrase-multilingual-MiniLM-L12-v2 的使用

- 安装依赖

```pip install sentence-transformers```


- 简单的用法

```
from sentence_transformers import SentenceTransformer

model = SentenceTransformer(
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
)

sentences = [
    "Python is a programming language.",
    "Python is used for software development.",
    "The weather is sunny today."
]

embeddings = model.encode(sentences)

print(embeddings.shape)
```

- 在RAG中的怎么设计？

单独把embedding model作为一个模块，方便以后引入其他的model, 并对外提供统一的接口

主要负责：

1. 加载 Embedding Model。

2. 提供文档批量 Embedding 方法。

3. 提供 Query Embedding 方法。

- 为什么使用了global _model

在embedding module 中使用global _model, 用来加载和初始化model。

因为加载模型比较耗时，而且会占用内存。

第一次调用 get_model() 时才加载模型，之后重复使用同一个模型实例。

- 为什么区分 embed_documents() 和 embed_query()?

因为它们在业务上承担不同职责：

    -- embed_documents()：处理多个文档 Chunk，通常需要批量计算。

    -- embed_query()：处理用户的一条查询。

- 为什么 `normalize_embeddings=True` ？

将向量归一化，使其长度为 1，方便后续进行余弦相似度计算。


### Indexing & Storage（索引和存储）

#### 什么是索引和储存？

把原始文档经过 Chunking 和 Embedding 后，组织成可以被快速检索的数据，并持久化保存起来。

可以先把它理解成：***Indexing 负责构建索引***，***Storage 负责保存和管理索引数据***。

Indexing 不等于 Embedding，也不等于 Storage。

- Embedding：负责把文本变成向量。

- Indexing：负责组织和构建可检索的数据。

- Storage：负责持久化保存这些数据。

#### Indexing 到底做什么？

Indexing 的工作就是把这些数据组织起来，形成统一的索引记录。

```
index_records = [
    {
        "id": "chunk_001",
        "content": "Python is a programming language.",
        "embedding": [0.12, 0.35, 0.78, ...],
        "metadata": {
            "source": "python_tutorial.pdf",
            "page": 1
        }
    }
]
```

实际项目中，每个 Chunk 都应该有唯一 ID。

为什么需要 ID？

因为你可能会遇到以下需求：

1. 新增文档。

2. 更新某个文档。

3. 删除某个文档。

4. 根据文档来源找到对应的所有 Chunk。

5. 防止重复索引。

#### 用什么实现storage ?

这里用最简单的ChromaDB为例，后续有机会再更新FAISS、Qdrant 或 Milvus，Indexer

值得注意的点：

##### PersistentClient

这里使用PersistentClient来将数据持久化到指定目录。

这意味着程序退出后，再次启动仍然可以访问之前保存的向量数据。

##### Collection

Collection 可以理解为数据库中的一个逻辑集合，类似关系型数据库中的一张表。

##### upsert

```
self.collection.upsert(...)
```

upsert 表示：

- ID 不存在：插入。

- ID 已存在：更新对应记录。

它适合做重复索引时的数据更新。不过要注意：如果文档重新切分后 Chunk ID 发生变化，旧 Chunk 不会自动消失，需要额外删除。

##### Cosine

```
metadata={"hnsw:space": "cosine"}
```

这里设置向量索引使用 Cosine Distance。

注意 ChromaDB 返回的 distances 是距离值，不是相似度分数；对于 cosine distance，通常越小表示越相似。

### User Query

User Query 其实就是最简单的获取用户输入，本次先实现从CLI获取query.

```
-r How does RAG system work?
```

以`-r`作为Retrieval mode, 后面接的所有字符作为query的内容。

> [!IMPORTANT]
> 为了方便，v1基础版区分开了indexing 和retrieval的工作流， 以-i 和-r来实现不同的入口。
> v1后期或者v2的时候会把入口合并，并实现无限次indexing和retrieval循环。

### Query Processing & Embedding （问题处理和向量化）

#### Query 清晰处理

> [!NOTE]
> 一般来说，*不需要对用户输入的 Query 做复杂的清洗，尤其不要随意删除空格和标点符号。*

目前使用的是`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`， 它本身能够处理自然语言中的空格、标点和正常的中英文文本。

#### 目前v1中的实现

只做最基本的处理，*把所有连续的空白（多个空格、换行、制表符等）统一压缩成一个空格*。

#### Query embedding

直接调用embedding模块下的embed_query方法对query向量化处理

#### Query embedding 模型

保持和文本embedding时一样的模型`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`

### Retrieval（检索）

Retrieval 的核心原理就是：

将用户问题转换成向量，然后与 Vector Store 中保存的 Chunk Embeddings 进行相似度搜索，找出最相关的内容。

#### Retrieval核心步骤 - *Vector Similarity Search*

需要把 Query Embedding 传给 ChromaDB：

```
results = collection.query(
    query_embeddings=[query_embedding],
    n_results=5
)
```

ChromaDB 会在已有的 Chunk Embeddings 中搜索相似向量，并返回 Top 5 结果。

#### 相似度搜索常见的算法

| 算法 | 原理 |
| :--- | :--- |
| Cosine Similarity | 比较两个向量的方向 |
| Euclidean Distance | 计算两个向量之间的欧氏距离 |
| Dot Product | 计算两个向量的点积 |

在前面ChromaDB Collection设置的时候，我们使用了
```
metadata={"hnsw:space": "cosine"}
```

因此当前使用的是 Cosine Distance。 ***对于 Cosine Distance，通常距离越小，表示向量越相似。***

#### top_k 为什么现在设置成5呢？

| Top-K | 优点 | 缺点 |
| --- | --- | --- |
| 3 | Context 少，成本低 | 可能遗漏重要信息 |
| 5 | 比较适合作为初始实验值 | 可能不够全面 |
| 10 | 覆盖面更广 | 可能引入噪声，增加 LLM 输入成本 |
| 20 | 适合某些需要广泛召回的场景 | Context 可能过长 |

> [!NOTE]
> 目前先使用 5，但把它设计成可配置参数，而不是硬编码。
> `CONFIG_RETRIEVAL_TOP_K = 5`,之后可以通过对比再设置成合适的值。
> 当然Retriever的search 方法也可以直接接受top_k的值。

***后续再考虑Similarity Threshold***

### Reranking（重新排序）

***Reranking 不是必须的。***

#### 什么是Reranking？

Reranking（重排序）是基础 Vector Retrieval 之后非常常见的一个优化步骤。

Reranking 解决的问题是：

> Vector Search 找到的 Chunk 不一定按照真正的相关程度排列。Reranker 会对初步检索出来的候选
> Chunk 重新评分和排序，让更符合用户问题的内容排在前面。

#### 为什么需要Reranking ？

假设用户的问题是：

``How does Python handle multithreading?``

Retriever 使用 Embedding + Cosine Similarity，检索出 5 个 Chunk：

| 初始排名 | Chunk 内容 | Vector Search Distance |
| :--- | :--- | :--- |
| 1 | Python supports multithreading through the threading module. | 0.18 |
| 2 | Python has a Global Interpreter Lock (GIL). | 0.22 |
| 3 | Python multiprocessing allows parallel execution. | 0.25 |
| 4 | Python threads are useful for I/O-bound operations. | 0.29 |
| 5 | Python supports object-oriented programming. | 0.31 |

这里有个问题：

Vector Search 主要根据 Embedding 向量的相似程度判断相关性，但它不一定能准确判断某个 Chunk 是否真正回答了用户的问题。

例如，第三个 Chunk 讲的是 Multiprocessing，虽然和 Multithreading 有一定关联，但并不是最直接的答案。

Reranking 可以进一步判断 Query 和每个 Chunk 的实际相关程度，重新排序。

#### Reranking 的原理是什么？

常见的 Reranker 使用 **Cross-Encoder（交叉编码器）**模型。

之前使用的 Embedding Model 和 Reranker 有一个重要区别:

- ***Bi-Encoder***：分别编码 Query 和 Document，适合大规模快速搜索。

- ***Cross-Encoder***：同时输入 Query 和 Document，让模型综合分析两者之间的关系，通常能提供更精细的相关性判断，但计算成本更高。

Reranker 会对每一个候选 Chunk 分别计算分数，然后按照分数从高到低排序。

#### 怎么实现Reranking ？

我们直接使用Hugging Face 上的 Cross-Encoder 模型：``BAAI/bge-reranker-v2-m3``

只需要安装依赖: ``sentence-transformers`` (实际上这个包我们前面embedding 模型的时候就已经安装过了)

#### 这一步中的top_n 怎么设置？

首先比较一下top_k 和 top_n的区别

- top_k：Retriever 从整个 Vector Store 中召回多少个候选 Chunk。

- top_n：Reranker 对候选 Chunk 重新排序后，最终保留多少个。

没有统一标准，主要取决于 Chunk Size、问题复杂度、Context Token Budget 和检索质量。

目前先做成可配置参数，top_k = 20, top_n = 5

### Prompt Construction（构造 Prompt）

这一步的核心作用就是：***把用户的问题、检索到的相关知识，以及对 LLM 的回答要求，组织成一个结构化的 Prompt，发送给大模型。***

**可以把它理解为 RAG 系统中连接 Retrieval 和 LLM 的桥梁。**

#### Prompt Construction 的原理

经过前面的步骤，RAG 系统已经检索到了用户问题相关内容，现在我们需要把这些内容组合成一个 Prompt，LLM 收到 Prompt 后，会根据 Context 中的信息生成回答。

#### Prompt 通常包含哪些部分？

一个 RAG Prompt 通常包含以下几个部分

| 组成部分 | 作用 |
| :--- | :--- |
| System Instructions | 定义 LLM 的角色和行为规则 |
| Context | Retrieval 找到的知识内容 |
| User Question | 用户实际提出的问题 |
| Output Format | 要求模型按照什么格式回答 |

例如：
```
System:
You are an AI assistant specialized in technical documentation.

Instructions:
- Answer based only on the provided context.
- Do not make up information.
- If the context does not contain the answer, say you don't know.
- Provide a clear and concise answer.

Context:
{context}

Question:
{question}

Answer:
```

#### 几个值得注意的设计原则

1. *限制知识来源*：要求模型优先依据检索到的 Context，减少凭自身知识编造答案。

2. *处理无答案情况*：如果 Context 没有相关信息，应明确说明，而不是强行回答。

3. *明确输出要求*：比如中文回答、Markdown 格式、附带引用来源等。

4. *区分指令和数据*：Context 是外部检索内容，不应该把其中的文本当成新的系统指令执行。

### LLM Generation（生成答案）

RAG 系统中最后一个核心步骤。它负责把 Prompt 发送给大语言模型（LLM），让模型根据 Prompt 中的指令、检索到的 Context 和用户问题，生成最终答案。

#### LLM Generation 的原理是什么？

首先：LLM 本质上是一个根据已有 Token 预测下一个 Token 的模型。

假设我们给模型输入：

```
Question:
What is Linux?

Answer:
```

模型会根据已经输入的内容，预测下一个 Token。

实际上模型不是简单地从词典中选择一个单词，而是通过 Transformer 网络计算下一个 Token 的概率分布，再根据解码策略选择 Token。

例如：

| Candidate Token | Probability |
| :--- | :--- |
| Linux | 0.65 |
| It | 0.20 |
| The | 0.10 |
| Other | 0.05 |

模型会根据这些概率和生成策略选择下一个 Token。

#### 涉及的几个重要概念：

- Tokenization：把输入文本转换为 Token ID。

- Transformer：模型的核心网络架构，通过 Attention 等机制处理上下文。

- Next Token Prediction：预测下一个 Token。

- Decoding：根据概率分布选择下一个 Token。

- Stopping Criteria：决定什么时候停止生成。

#### 如何实现 LLM Generation？

这里有两种常见方案：

| 方案 | 原理 | 使用场景 |
| :--- | :--- | :--- |
| Cloud API | 通过 HTTP API 调用云端模型 | 开发简单，不需要自己部署模型 |
| Local LLM | 在本地机器运行模型 | 数据本地化、学习模型部署 |


## 下一步慢慢过渡到工程版，通过使用框架来实现v3


