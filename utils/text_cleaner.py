"""
text_cleaner.py
---------------
Lightweight text normalization helpers shared across the analyzer.
"""

from __future__ import annotations
import re
import string
from typing import List

_WS_RE = re.compile(r"\s+")
_BULLET_RE = re.compile(r"[•▪◦‣·]")


def clean_text(text: str) -> str:
    """Lowercase, strip bullets and collapse whitespace."""
    if not text:
        return ""
    text = _BULLET_RE.sub(" ", text)
    text = text.replace("\u2019", "'").replace("\u2013", "-")
    text = _WS_RE.sub(" ", text)
    return text.strip()


def normalize(text: str) -> str:
    """Lowercased clean text (used for matching)."""
    return clean_text(text).lower()


def tokenize(text: str) -> List[str]:
    """Simple punctuation-aware tokenizer (fallback when spaCy is absent)."""
    text = text.translate(str.maketrans(string.punctuation, " " * len(string.punctuation)))
    return [t for t in text.lower().split() if t]


def split_sentences(text: str) -> List[str]:
    """Naive sentence splitter for the fallback path."""
    parts = re.split(r"(?<=[.!?])\s+|\n+", text)
    return [p.strip() for p in parts if p.strip()]


# Common English stopwords for keyword extraction fallback
STOPWORDS = {
    "the", "and", "for", "with", "you", "are", "will", "have", "this", "that",
    "from", "not", "can", "all", "been", "their", "our", "your", "more", "they",
    "also", "each", "its", "per", "must", "should", "may", "able", "both", "most",
    "into", "such", "these", "those", "when", "who", "how", "what", "which",
    "where", "would", "could", "some", "any", "using", "about", "including",
    "well", "other", "etc", "team", "work", "role", "job", "experience",
}
