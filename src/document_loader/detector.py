"""
detector.py
File Type Detector

Support different confidence levels detection.
    Confidence:
        HIGH   - Magic Number (Default)
        MEDIUM - MIME Type
        LOW    - Filename extension (Dev purpose)
"""
import mimetypes
import magic
from enum import Enum
from pathlib import Path
from .exceptions import UnsupportedFileTypeError


class Confidence(Enum):
    HIGH = 0
    MEDIUM = 1
    LOW = 2

    @property
    def label(self):
        return self.name.lower()


class FileType(Enum):
    TXT = "txt"
    PDF = "pdf"
    DOC = "doc"
    DOCX = "docx"
    MARKDOWN = "markdown"


class FileTypeDectecot:

    """
    Define 2 different maps for extension/mime to FileType
    """
    EXTENSION_MAP = {
        ".txt": FileType.TXT,
        ".pdf": FileType.PDF,
        ".doc": FileType.DOC,
        ".docx": FileType.DOCX,
        ".md": FileType.MARKDOWN,
    }

    MIME_MAP = {
        "application/pdf": FileType.PDF,
        "text/plain": FileType.TXT,
        "application/msword": FileType.DOC,
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document": FileType.DOCX,
        "text/markdown": FileType.MARKDOWN,
    }

    def __init__(self, confidence=2):
        self.confidence = Confidence(confidence)

    def detect_file_type(self, path: str):
        """
        Choose the right method for different file type detector
        according to the pre-defined confidence level
        """
        if self.confidence.value == 0:
            return self.detect_by_magic(path)

        elif self.confidence.value == 1:
            return self.detect_by_mime(path)

        elif self.confidence.value == 2:
            return self.detect_by_suffix(path)

        else:
            raise ValueError(
                f"Unsupported Confidence level {self.confidence.name} for File Type Detector"
            )

    def detect_by_magic(cls, path: str):
        """
        Detect file type by reads leading bytes and compares them against a built‑in table of known signatures
        This relies on additional dependency library: python-magic
        """
        try:
            m = magic.Magic(mime=True)
            return cls.MIME_MAP.get(m.from_file(path))
        except Exception:
            raise UnsupportedFileTypeError("Unknown File Type or File Type not supported yet.")

    def detect_by_mime(cls, path: str):
        """
        Detect file type by mime using built-in mimetypes
        This method is still not read content from file, so will have the same problem like by suffix
        """
        file_path = Path(path)
        mime, _ = mimetypes.guess_type(file_path)

        return cls.MIME_MAP.get(mime)

    def detect_by_suffix(cls, path: str):
        """
        Detect file type by using pathlib.Path instead of using split(".")[-1]
        Because Path can handle filename without suffix, but split need to deal with those manually
        """
        file_path = Path(path)
        extension = file_path.suffix.lower()

        return cls.EXTENSION_MAP.get(extension)
