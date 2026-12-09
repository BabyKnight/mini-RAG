"""
chunker.py
Split the document into several chunks by chunking ruls
"""

# Can be placed in a unified configuration file
CONFIG_CHUNK_RULE = "SIZE"
CONFIG_CHUNK_SIZE = 500
CONFIG_CHUNK_OVERLAP = 100


def chunk_by_fixed_size(documents):
    """
    Chunk according to fixed size
    Faster and simple
    """
    print("using chunk by size")
    print(documents)


def chunk_by_paragraph(documents):
    """
    Chunk according to the paragraph
    """
    return [p.strip() for p in documents.split("\n\n") if p.strip()]


def dummy_chunker(documents):
    """
    dummy chunker need to be impliment
    """
    print(
        "This is a dummy chunker, the configured chunking rule is not supported now"
    )
    return None


CHUNK_RULE_MAP = {
    "SIZE": chunk_by_fixed_size,
    "PARAGRAPH": chunk_by_paragraph,
    "DELIMITER-BASED": dummy_chunker,
    "RECURSIVE_CHAR": dummy_chunker,
    "SEMANTIC": dummy_chunker,
    "STRUCTURE-AWARE": dummy_chunker,
    "LLM-BASED": dummy_chunker,
    "SENTENCE": dummy_chunker,
}


def split_into_chunks(documents, chunking_rule="SIZE"):
    """
    Split the document content into chunks according to the chunking rule
    """
    if chunking_rule not in CHUNK_RULE_MAP:
        raise ValueError(
            f"Unsupported chunking rule: {chunking_rule}, available: {list(CHUNK_RULE_MAP.keys())}"
        )

    # get the callable chunker
    chunker = CHUNK_RULE_MAP.get(chunking_rule)

    return chunker(documents)
