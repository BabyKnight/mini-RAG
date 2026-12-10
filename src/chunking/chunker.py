"""
chunker.py
Split the document into several chunks by chunking ruls
"""
import tiktoken
from copy import deepcopy
from document_loading.document import Document

# Can be placed in a unified configuration file
CONFIG_CHUNK_RULE = "SIZE"
CONFIG_CHUNK_CHAR_SIZE = 1000
CONFIG_CHUNK_CHAR_OVERLAP = 200
CONFIG_CHUNK_TOKEN_SIZE = 512
CONFIG_CHUNK_TOKEN_OVERLAP = 50


def chunk_by_char(documents):
    """
    Chunk according to fixed character size
    Faster and simple
    """
    start = 0
    while start < len(documents):
        end = start + CONFIG_CHUNK_CHAR_SIZE
        chunk = documents[start:end]
        yield chunk

        # go back a little bit with defined overlap
        start = end - CONFIG_CHUNK_CHAR_OVERLAP


def chunk_by_token(documents):
    """
    Chunk according to fixed token size
    Closer to real RAG system,
        since token is used in many places like limitation of embedding
    require additional dependency: tiktoken
    #TODO: there are more Tokenizer can be used, transformers for LLM like Llama、Qwen、BERT
    """
    encoding = tiktoken.get_encoding("cl100k_base")
    tokens = encoding.encode(documents)

    start = 0
    while start < len(tokens):
        end = start + CONFIG_CHUNK_TOKEN_SIZE
        chunk = tokens[start:end]
        yield chunk

        # go back a little bit with defined overlap
        start = end - CONFIG_CHUNK_TOKEN_OVERLAP


def chunk_by_paragraph(documents):
    """
    Chunk according to the paragraph
    """
    return [p.strip() for p in documents.split("\n\n") if p.strip()]


separators = ["\n\n", "\n", ". ", " ", ""]

def chunk_by_recursive_character_splitting(documents, separators=None):
    """
    Chunk according to the Recursive character splitting Strategy
    Priority for Separators:
        "\n\n" -   # Paragraph
        "\n"   -   # Line
        " "    -   # Word
        ""     -   # Character
    Leverage the chunk size and overlap setting from the character based fixed size Strategy
    """
    if separators is None:
        separators = ["\n\n", "\n", ". ", " ", ""]

    if not documents or not documents.strip():
        return []


    # 1. Recursive Splitting
    def split_recursive(text, remaining_separators):

        if len(text) <= CONFIG_CHUNK_CHAR_SIZE:
            return [text]

        # final fallback: character splitting
        if not remaining_separators:
            return [
                text[i:i+CONFIG_CHUNK_CHAR_SIZE]
                for i in range(0, len(text), CONFIG_CHUNK_CHAR_SIZE)
            ]

        # find the highest priority separator
        separator = remaining_separators[0]
        next_seps = remaining_separators[1:]

        for i, sep in enumerate(remaining_separators):
            if sep == "" or sep in text:
                separator = sep
                next_seps = remaining_separators[i + 1:]
                break

        # Split while preserving separators
        if separator == "":
            splits = list[text]
        else:
            parts = text.split(separator)

            # keep the original format by add back the separator except the last split
            splits = [part + separator for part in parts[-1]]

            if parts[-1]:
                splits.append(parts[-1])

        good_splits = []
        final_chunks = []

        for split in splits:
            if len(split) <= CONFIG_CHUNK_CHAR_SIZE:
                good_splits.append(split)

            else:
                # merge previous smaill splits first
                if good_splits:
                    final_chunks.extent(merge_splits(good_splits))
                    good_splits = []

                final_chunks.extend(split_recursive(split, next_seps))

            if good_splits:
                final_chunks.extend(merge_splits(good_splits))

        return final_chunks


    # Merge Splits
    def merge_splits(splits):

        chunks = []
        current = []
        total_length = 0

        for split in splits:
            split_len = len(split)

            if current and total_length + split_len > CONFIG_CHUNK_CHAR_SIZE:
                chunks.append("".join(current).strip())

                # keep previous splits as overlap
                while current and (
                    total_length > CONFIG_CHUNK_CHAR_OVERLAP
                    or total_length + split_len > CONFIG_CHUNK_CHAR_SIZE
                ):
                    removed = current.pop(0)
                    total_length -= len(removed)

            current.append(split)
            total_length += split_len

        if current:
            chunks.append("".join(current).strip())

        return [chunk for chunk in chunks if chunk]

    return split_recursive(documents, separators)


def dummy_chunker(documents):
    """
    dummy chunker need to be impliment
    """
    print(
        "This is a dummy chunker, the configured chunking rule is not supported now"
    )
    return None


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


def split_into_chunks(document, chunking_rule="RECURSIVE_CHAR"):
    """
    Split the document content into chunks according to the chunking rule
    """
    if chunking_rule not in CHUNK_RULE_MAP:
        raise ValueError(
            f"Unsupported chunking rule: {chunking_rule}, available: {list(CHUNK_RULE_MAP.keys())}"
        )

    # get the callable chunker
    chunker = CHUNK_RULE_MAP.get(chunking_rule)

    all_chunks = []

    # add additional steps to add metadata in return chunks
    # 1. extract each content and call the original chunker
    contents = chunker(document.content)

    # 2. convert each chunk string into a Document with original metadata
    for content in contents:

        if not content.strip():
            continue

        metadata = deepcopy(document.metadata)
        metadata["chunk_index"] = len(all_chunks)

        all_chunks.append(
            Document(
                content=content,
                metadata=metadata
            )
        )

    return all_chunks
