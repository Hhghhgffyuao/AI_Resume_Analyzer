"""
pdf_parser.py
-------------
Extract text from PDF resumes. Uses pdfplumber (layout aware) with a
PyPDF2 fallback. Accepts a path or a file-like object (Streamlit upload).
"""

from __future__ import annotations
from typing import Union, IO


def extract_text(file_obj: Union[str, IO]) -> str:
    """Return the extracted plain text of a PDF, or '' on failure."""
    text = _try_pdfplumber(file_obj)
    if text.strip():
        return text
    return _try_pypdf2(file_obj)


def _try_pdfplumber(file_obj) -> str:
    try:
        import pdfplumber
        if hasattr(file_obj, "seek"):
            file_obj.seek(0)
        with pdfplumber.open(file_obj) as pdf:
            return "\n".join(page.extract_text() or "" for page in pdf.pages)
    except Exception:
        return ""


def _try_pypdf2(file_obj) -> str:
    try:
        import PyPDF2
        if hasattr(file_obj, "seek"):
            file_obj.seek(0)
        reader = PyPDF2.PdfReader(file_obj)
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    except Exception:
        return ""
