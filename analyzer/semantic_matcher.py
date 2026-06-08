"""
semantic_matcher.py
-------------------
Semantic similarity engine (Phase 1.2 / Phase 1.7).

Primary path  : SentenceTransformer 'all-MiniLM-L6-v2' embeddings + cosine.
Fallback path : scikit-learn TF-IDF vectors + cosine similarity.

The same interface is used regardless of which backend is active, so the rest
of the application is agnostic to whether transformers are installed.
"""

from __future__ import annotations
from typing import List
import numpy as np

from models.transformer_models import ModelManager


class SemanticMatcher:
    """Compute semantic similarity between texts and phrases."""

    def __init__(self) -> None:
        self.embedder = ModelManager.get_embedder()
        self.using_transformers = self.embedder is not None
        self._tfidf = None  # lazily built for the fallback path

    # ------------------------------------------------------------------ API
    def text_similarity(self, text_a: str, text_b: str) -> float:
        """Return a 0..1 semantic similarity score between two texts."""
        if not text_a.strip() or not text_b.strip():
            return 0.0
        if self.using_transformers:
            emb = self.embedder.encode([text_a, text_b], normalize_embeddings=True)
            return float(np.clip(np.dot(emb[0], emb[1]), 0.0, 1.0))
        return self._tfidf_similarity(text_a, text_b)

    def phrase_matches(self, phrase: str, candidates: List[str],
                       threshold: float = 0.6) -> List[tuple]:
        """Return [(candidate, score), ...] for candidates semantically
        similar to ``phrase`` above ``threshold`` (used for synonym matching)."""
        if not candidates:
            return []
        if self.using_transformers:
            vecs = self.embedder.encode([phrase] + candidates,
                                        normalize_embeddings=True)
            base, others = vecs[0], vecs[1:]
            scores = others @ base
        else:
            scores = self._tfidf_vector_scores(phrase, candidates)
        out = [(c, float(s)) for c, s in zip(candidates, scores) if s >= threshold]
        return sorted(out, key=lambda x: x[1], reverse=True)

    def best_match(self, text: str, options: List[str]) -> tuple:
        """Return (best_option, score) - the option most similar to ``text``."""
        if not options:
            return ("", 0.0)
        if self.using_transformers:
            vecs = self.embedder.encode([text] + options,
                                        normalize_embeddings=True)
            scores = vecs[1:] @ vecs[0]
        else:
            scores = self._tfidf_vector_scores(text, options)
        idx = int(np.argmax(scores))
        return (options[idx], float(scores[idx]))

    # -------------------------------------------------------- TF-IDF fallback
    def _tfidf_similarity(self, a: str, b: str) -> float:
        """Lexical similarity: word TF-IDF cosine, backed up by a character
        n-gram signal and token overlap so related texts are not scored 0."""
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.metrics.pairwise import cosine_similarity
        scores = []
        for analyzer, ngram in (("word", (1, 2)), ("char_wb", (3, 5))):
            try:
                vec = TfidfVectorizer(analyzer=analyzer, ngram_range=ngram,
                                      stop_words="english" if analyzer == "word" else None).fit([a, b])
                m = vec.transform([a, b])
                scores.append(float(cosine_similarity(m[0], m[1])[0][0]))
            except ValueError:
                continue
        lexical = max(scores) if scores else 0.0
        return float(np.clip(lexical, 0.0, 1.0))

    def _tfidf_vector_scores(self, text: str, candidates: List[str]) -> np.ndarray:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.metrics.pairwise import cosine_similarity
        corpus = [text] + candidates
        try:
            vec = TfidfVectorizer(stop_words="english").fit(corpus)
            m = vec.transform(corpus)
            return cosine_similarity(m[0], m[1:]).flatten()
        except ValueError:
            return np.zeros(len(candidates))
