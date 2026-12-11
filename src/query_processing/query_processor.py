"""
query_processor.py
A very basic query normalization
Task itself is quite simple, but reserved for future implimentation for more
"""
import re


def process_query(query):
    """
    Basic query normalization.
    """

    if not isinstance(query, str):
        raise TypeError("Query must be a string")

    # Remove leading and trailing whitespace
    query = query.strip()

    # Normalize consecutive whitespace characters
    query = re.sub(r"\s+", " ", query)

    if not query:
        raise ValueError("Query cannot be empty")

    return query
