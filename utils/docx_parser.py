"""
docx_parser.py
--------------
Extract text from DOCX resumes using python-docx. Captures both paragraphs
and table cells so that tabular resumes are not lost.
"""

from __future__ import annotations
from typing import Union, IO


def extract_text(file_obj: Union[str, IO]) -> str:
    """Return the extracted plain text of a DOCX file, or '' on failure."""
    try:
        from docx import Document
        if hasattr(file_obj, "seek"):
            file_obj.seek(0)
        doc = Document(file_obj)
        parts = [p.text for p in doc.paragraphs]
        for table in doc.tables:
            for row in table.rows:
                for cell in row.cells:
                    if cell.text:
                        parts.append(cell.text)
        return "\n".join(parts)
    except Exception:
        return ""
