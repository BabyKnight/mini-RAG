"""
exceptions.py
Custom exceptions for document loading pipeline
"""


class UnsupportedFileTypeError(Exception):
    """
    Raise when the file type is not supported now
    """
    pass


class UnknownFileTypeError(Exception):
    """
    Raise when the file type cannot be identified
    """
    pass
