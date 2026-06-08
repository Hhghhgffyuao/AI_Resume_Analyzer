"""
skill_extractor.py
------------------
Skill extraction using NLP (Phase 1.3, 1.6, 1.7 + FIX #4).

    * Primary  : spaCy tokenization + lemmatization + PhraseMatcher over the
                 skill taxonomy, plus noun-chunk extraction for arbitrary
                 job-description requirement phrases.
    * Fallback : word-boundary regex + domain-suffix phrase patterns.
    * Synonyms : alias dictionary so e.g. "predictive modeling" -> "machine learning".
    * Grouping : every detected skill mapped to its taxonomy category.

FIX #4: ``extract_requirements`` pulls *any* required-skill phrase from a job
description - including phrases that are not in the taxonomy (e.g. "dragon
handling", "storm scheduling") - using noun chunks and domain-suffix patterns.
"""

from __future__ import annotations
import re
from typing import Dict, List, Set

from data.skills_db import (
    ALL_TECHNICAL_SKILLS, SOFT_SKILLS, SKILL_SYNONYMS, SKILL_TO_GROUP,
    ALL_SKILLS,
)
from models.transformer_models import ModelManager
from utils.text_cleaner import normalize, STOPWORDS

# Nouns that typically end a "skill" phrase in a job description (FIX #4)
_SKILL_SUFFIXES = (
    "management", "operations", "handling", "scheduling", "tracking",
    "systems", "system", "analysis", "analytics", "development",
    "engineering", "design", "testing", "intelligence", "coordination",
    "monitoring", "security", "administration", "modeling", "modelling",
    "optimization", "automation", "integration", "communication",
    "wrangling", "forecasting", "reporting",
)
_SUFFIX_RE = re.compile(
    r"\b((?:[a-z][a-z+.#/-]*\s+){0,2}(?:" + "|".join(_SKILL_SUFFIXES) + r"))\b",
    re.IGNORECASE,
)
# Standalone soft/domain single words worth capturing on their own
_STANDALONE = {"communication", "leadership", "teamwork", "collaboration",
               "forecasting", "reporting"}


class SkillExtractor:
    """Extract canonical skills from resumes and requirement phrases from JDs."""

    def __init__(self) -> None:
        self.nlp = ModelManager.get_nlp()
        self._matcher = self._build_phrase_matcher()

    # ------------------------------------------------------- matcher setup
    def _build_phrase_matcher(self):
        if self.nlp is None:
            return None
        try:
            from spacy.matcher import PhraseMatcher
            matcher = PhraseMatcher(self.nlp.vocab, attr="LOWER")
            patterns = list(ALL_SKILLS) + list(SKILL_SYNONYMS.keys())
            matcher.add("SKILL", [self.nlp.make_doc(p) for p in patterns])
            return matcher
        except Exception:
            return None

    # --------------------------------------------------- resume skills API
    def extract_skills(self, text: str) -> Dict[str, List[str]]:
        """Return canonical taxonomy skills split into 'technical' and 'soft'."""
        canonical = self._canonicalize(self._raw_matches(text))
        technical = sorted({s for s in canonical if s in ALL_TECHNICAL_SKILLS})
        soft = sorted({s for s in canonical if s in SOFT_SKILLS})
        return {"technical": technical, "soft": soft}

    def group_skills(self, skills: List[str]) -> Dict[str, List[str]]:
        """Group canonical skills by taxonomy category (Phase 1.6)."""
        groups: Dict[str, List[str]] = {}
        for s in skills:
            groups.setdefault(SKILL_TO_GROUP.get(s, "Other"), []).append(s)
        return {g: sorted(v) for g, v in sorted(groups.items())}

    # ---------------------------------------- JD requirement API (FIX #4)
    def extract_requirements(self, jd_text: str) -> List[str]:
        """Extract required-skill phrases from a job description, including
        phrases that are not in the taxonomy (noun chunks + suffix patterns)."""
        phrases: Set[str] = set()

        # 1) canonical taxonomy skills explicitly named in the JD
        phrases |= self._canonicalize(self._raw_matches(jd_text))

        # 2) spaCy noun chunks (primary, when the model is present)
        if self.nlp is not None and self.nlp.has_pipe("parser"):
            try:
                doc = self.nlp(jd_text[:100000])
                for chunk in doc.noun_chunks:
                    cleaned = self._clean_phrase(chunk.text)
                    if self._is_candidate(cleaned):
                        phrases.add(cleaned)
            except Exception:
                pass

        # 3) domain-suffix phrase patterns (works on the fallback path too)
        for m in _SUFFIX_RE.findall(jd_text):
            cleaned = self._clean_phrase(m)
            if self._is_candidate(cleaned):
                phrases.add(cleaned)

        # 4) explicit short list items (comma / bullet / newline separated)
        for item in re.split(r"[,\u2022\n;]|\band\b", jd_text):
            cleaned = self._clean_phrase(item)
            if cleaned in _STANDALONE or (
                    self._is_candidate(cleaned) and cleaned.endswith(_SKILL_SUFFIXES)):
                phrases.add(cleaned)

        # prefer multi-word/domain phrases, then taxonomy skills
        ordered = sorted(phrases, key=lambda p: (-len(p.split()), p))
        return ordered[:25]

    def match_requirements(self, requirements: List[str],
                           resume_text: str) -> Dict[str, List[str]]:
        """Split required phrases into those found vs missing in the resume."""
        resume_low = normalize(resume_text)
        resume_skills = set(self.extract_skills(resume_text)["technical"]) | \
            set(self.extract_skills(resume_text)["soft"])
        found, missing = [], []
        for req in requirements:
            canonical = SKILL_SYNONYMS.get(req, req)
            hit = (canonical in resume_skills) or (req in resume_skills) or \
                  self._phrase_in_text(req, resume_low)
            (found if hit else missing).append(req)
        return {"required": requirements, "found": sorted(found),
                "missing": sorted(missing)}

    # ------------------------------------------------------------ internals
    def _raw_matches(self, text: str) -> Set[str]:
        if self.nlp is not None and self._matcher is not None:
            return self._spacy_matches(text)
        return self._regex_matches(text)

    def _spacy_matches(self, text: str) -> Set[str]:
        doc = self.nlp(text[:100000])
        out = {doc[s:e].text.lower() for _, s, e in self._matcher(doc)}
        if doc.has_annotation("LEMMA"):
            lemmas = {t.lemma_.lower() for t in doc}
            out |= {s for s in ALL_SKILLS if s in lemmas}
        return out

    def _regex_matches(self, text: str) -> Set[str]:
        low = normalize(text)
        out: Set[str] = set()
        for phrase in list(ALL_SKILLS) + list(SKILL_SYNONYMS.keys()):
            if re.search(r"(?<![a-z0-9])" + re.escape(phrase) + r"(?![a-z0-9])", low):
                out.add(phrase)
        return out

    def _canonicalize(self, raw: Set[str]) -> Set[str]:
        out: Set[str] = set()
        for item in raw:
            if item in SKILL_SYNONYMS:
                out.add(SKILL_SYNONYMS[item])
            elif item in ALL_SKILLS:
                out.add(item)
        return out

    @staticmethod
    def _clean_phrase(text: str) -> str:
        text = normalize(text)
        # drop leading determiners / common JD verbs
        text = re.sub(r"^(a|an|the|strong|excellent|good|proven|hands[- ]on|"
                      r"experience|experienced|in|with|of|for|and|knowledge|"
                      r"ability|skills?|expertise)\s+", "", text)
        return text.strip(" .,:-")

    @staticmethod
    def _is_candidate(phrase: str) -> bool:
        if not phrase or len(phrase) < 3:
            return False
        words = phrase.split()
        if len(words) > 4:
            return False
        if all(w in STOPWORDS for w in words):
            return False
        return True

    @staticmethod
    def _phrase_in_text(phrase: str, text_low: str) -> bool:
        if phrase in text_low:
            return True
        # match on the head noun for 2+ word phrases (e.g. "cloud management")
        words = phrase.split()
        if len(words) >= 2:
            return bool(re.search(r"\b" + re.escape(words[-1]) + r"\b", text_low)
                        and re.search(r"\b" + re.escape(words[0]) + r"\b", text_low))
        return False


# ===========================================================================
#  Phrase / requirement extraction (Fix #4)
#  Captures multi-word domain phrases that are NOT in the taxonomy, e.g.
#  "dragon handling", "storm scheduling", "magical tracking systems".
# ===========================================================================
import re as _re

_PHRASE_STOP = {
    "experience", "knowledge", "ability", "skills", "skill", "strong",
    "proficiency", "understanding", "familiarity", "expertise", "years",
    "required", "preferred", "plus", "etc", "including", "various", "good",
    "excellent", "proven", "demonstrated", "responsibilities", "requirements",
    "senior", "junior", "lead", "the", "a", "an", "and", "or", "with", "of",
    "in", "to", "for", "on", "as", "is", "are", "be", "must", "should", "will",
    "we", "you", "our", "your", "their", "this", "that", "these", "those",
}
_SEGMENT_SPLIT = _re.compile(r"[\n\r•▪◦‣\-\u2013,;:/|]+|\s+(?:and|or|with|including)\s+",
                             _re.IGNORECASE)
_CLEAN_EDGE = _re.compile(r"^[^a-z0-9]+|[^a-z0-9]+$", _re.IGNORECASE)


def _normalize_phrase(text: str) -> str:
    text = _CLEAN_EDGE.sub("", text.lower().strip())
    tokens = [t for t in text.split() if t]
    # drop leading stopwords/verbs
    while tokens and tokens[0] in _PHRASE_STOP:
        tokens.pop(0)
    while tokens and tokens[-1] in _PHRASE_STOP:
        tokens.pop()
    return " ".join(tokens)


def _extend_skill_extractor():
    """Attach phrase-extraction methods to SkillExtractor."""

    def extract_phrases(self, text: str, max_phrases: int = 25):
        """Extract candidate skill/requirement phrases.

        Uses spaCy noun-chunk extraction when available (Fix #4), otherwise a
        bullet/clause splitter. Always merges in taxonomy skill matches so
        canonical skills are never lost.
        """
        phrases = []

        if self.nlp is not None and self.nlp.has_pipe("parser"):
            try:
                doc = self.nlp(text[:100000])
                for chunk in doc.noun_chunks:
                    p = _normalize_phrase(chunk.text)
                    if self._good_phrase(p):
                        phrases.append(p)
            except Exception:
                pass

        if not phrases:  # fallback: split bullets / clauses
            for seg in _SEGMENT_SPLIT.split(text):
                p = _normalize_phrase(seg)
                if self._good_phrase(p):
                    phrases.append(p)

        # merge taxonomy skills (canonical) so known skills are explicit
        taxo = self.extract_skills(text)
        phrases.extend(taxo["technical"] + taxo["soft"])

        # de-duplicate, preserve order
        seen, out = set(), []
        for p in phrases:
            if p and p not in seen:
                seen.add(p)
                out.append(p)
        return out[:max_phrases]

    def _good_phrase(self, p: str) -> bool:
        if not p:
            return False
        toks = p.split()
        if not (1 <= len(toks) <= 4):
            return False
        if len(p) < 3:
            return False
        if all(t in _PHRASE_STOP for t in toks):
            return False
        return True

    SkillExtractor.extract_phrases = extract_phrases
    SkillExtractor._good_phrase = _good_phrase


_extend_skill_extractor()
