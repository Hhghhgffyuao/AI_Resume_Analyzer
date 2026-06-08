"""
transformer_models.py
---------------------
Lazy, cached loader for the heavy NLP models used across the project.

Primary engine:
    * spaCy            -> tokenization, lemmatization, NER  (en_core_web_sm)
    * SentenceTransformer 'all-MiniLM-L6-v2' -> semantic embeddings

The loader is defensive: if a model (or its package) is not available, the
corresponding getter returns ``None`` and the calling module transparently
falls back to a lightweight scikit-learn implementation. This guarantees the
application always runs, while using real transformer embeddings whenever the
environment is fully provisioned.

Run once on a machine with internet to install the models:
    pip install -r requirements.txt
    python -m spacy download en_core_web_sm
"""

from __future__ import annotations
import functools
import logging
from typing import Optional

logger = logging.getLogger(__name__)

# The compact, fast, widely used sentence-embedding model requested in the spec
EMBED_MODEL_NAME = "all-MiniLM-L6-v2"
SPACY_MODEL_NAME = "en_core_web_sm"


class ModelManager:
    """Singleton-style manager that loads and caches NLP models once."""

    _nlp = None
    _embedder = None
    _nlp_loaded = False
    _embedder_loaded = False

    # -- spaCy --------------------------------------------------------------
    @classmethod
    def get_nlp(cls):
        """Return a cached spaCy pipeline, or ``None`` if unavailable."""
        if cls._nlp_loaded:
            return cls._nlp
        cls._nlp_loaded = True
        try:
            import spacy
            try:
                cls._nlp = spacy.load(SPACY_MODEL_NAME)
            except OSError:
                # Model not downloaded - fall back to a blank English pipeline
                logger.warning("spaCy model '%s' not found; using blank "
                               "pipeline. Run: python -m spacy download %s",
                               SPACY_MODEL_NAME, SPACY_MODEL_NAME)
                cls._nlp = spacy.blank("en")
                if "sentencizer" not in cls._nlp.pipe_names:
                    cls._nlp.add_pipe("sentencizer")
        except Exception as exc:  # spaCy not installed
            logger.warning("spaCy unavailable (%s); NLP falls back to regex.", exc)
            cls._nlp = None
        return cls._nlp

    # -- Sentence Transformer ----------------------------------------------
    @classmethod
    def get_embedder(cls):
        """Return a cached SentenceTransformer, or ``None`` if unavailable."""
        if cls._embedder_loaded:
            return cls._embedder
        cls._embedder_loaded = True
        try:
            from sentence_transformers import SentenceTransformer
            cls._embedder = SentenceTransformer(EMBED_MODEL_NAME)
            logger.info("Loaded sentence-transformer '%s'.", EMBED_MODEL_NAME)
        except Exception as exc:  # not installed / no network for download
            logger.warning("SentenceTransformer unavailable (%s); semantic "
                           "matching falls back to TF-IDF.", exc)
            cls._embedder = None
        return cls._embedder

    @classmethod
    def has_embedder(cls) -> bool:
        return cls.get_embedder() is not None

    @classmethod
    def has_spacy_model(cls) -> bool:
        nlp = cls.get_nlp()
        return nlp is not None and nlp.has_pipe("tok2vec") is False or nlp is not None


# Streamlit-friendly cached accessors (st.cache_resource if available) --------
def _maybe_streamlit_cache(func):
    try:
        import streamlit as st
        return st.cache_resource(func)
    except Exception:
        return functools.lru_cache(maxsize=1)(func)


@_maybe_streamlit_cache
def load_nlp():
    return ModelManager.get_nlp()


@_maybe_streamlit_cache
def load_embedder():
    return ModelManager.get_embedder()
