"""
loader.py
File Loader

Support load file from different file types
"""
import pdfplumber

from .detector import FileType, FileTypeDectecot
from .exceptions import UnsupportedFileTypeError
from .document import Document


def load_txt(file_path):
    """
    Read the content from the plain text file
    """
    with open(file_path, "r", encoding="utf-8") as f:
        # need to handle the large file, using like yield, leave it later or phase 2
        content = f.read()

    return content


def load_pdf(file_path):
    """
    Read the content from the pdf file
    """
    content = ""

    with pdfplumber.open(file_path) as f:
        for page in f.pages:
            page_text = page.extract_text()
            if page_text:
                content += page_text + "\n"

    return content


LOADERS = {
    FileType.TXT: load_txt,
    FileType.PDF: load_pdf,
}


def load_document(file_path):
    """
    Loader Dispatcher, call different file loader according to the file type
    """

    # Detect file type
    ftd = FileTypeDectecot()
    file_type = ftd.detect_file_type(file_path)

    # Get loader
    loader = LOADERS.get(file_type)

    if loader is None:
        raise UnsupportedFileTypeError(f"Unsupported file type: {file_type}.")

    # Execute loader and pass file path
    file_content = loader(file_path)

    document = Document(
        content = file_content,
        metadata = {
            "source": file_path,
            "file_type": file_type.value,
        }
    )

    return document
