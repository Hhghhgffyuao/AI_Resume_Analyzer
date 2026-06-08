"""
info_extractor.py
-----------------
Experience, education and achievement extraction (Phase 1.4, 1.5, 3.5).

Combines spaCy NER (organizations, dates) with targeted regular expressions
for years of experience, internships, projects, degrees, certifications and
quantified achievements. Falls back to pure regex when spaCy is unavailable.

NOTE: This module is an addition to the requested folder structure. It keeps
the heavier resume-parsing logic out of skill_extractor.py for cleaner OOP.
It lives inside the ``analyzer`` package alongside the other components.
"""

from __future__ import annotations
import re
from typing import Dict, List

from models.transformer_models import ModelManager

# --- experience -------------------------------------------------------------
_YEARS_RE = re.compile(
    r"(\d{1,2})\s*\+?\s*(?:years?|yrs?)\s+(?:of\s+)?(?:experience|exp)",
    re.IGNORECASE,
)
_INTERN_RE = re.compile(r"\binternship\b|\bintern\b", re.IGNORECASE)
_PROJECT_RE = re.compile(r"\bprojects?\b", re.IGNORECASE)

# --- education --------------------------------------------------------------
_DEGREE_RE = re.compile(
    r"\b(ph\.?d|doctorate|m\.?s\.?c?|master(?:'s)?|mba|b\.?s\.?c?|"
    r"bachelor(?:'s)?|b\.?tech|m\.?tech|b\.?e\.?|associate)\b",
    re.IGNORECASE,
)
_UNIVERSITY_RE = re.compile(
    r"\b([A-Z][A-Za-z.&]+(?:\s+[A-Z][A-Za-z.&]+){0,4}\s+"
    r"(?:University|College|Institute|Institute of Technology|School))\b"
)
_CERT_RE = re.compile(
    r"\b(certified|certification|certificate|aws certified|"
    r"pmp|cissp|ceh|comptia|azure fundamentals|google cloud certified)\b",
    re.IGNORECASE,
)

# --- achievements (Phase 3.5) ----------------------------------------------
_PERCENT_RE = re.compile(r"\b\d{1,3}(?:\.\d+)?\s*%")
_MONEY_RE = re.compile(r"[$€£]\s?\d[\d,]*(?:\.\d+)?\s?(?:k|m|bn|million|billion)?",
                       re.IGNORECASE)
_MULTIPLIER_RE = re.compile(r"\b\d+(?:\.\d+)?\s?x\b", re.IGNORECASE)
_TEAM_RE = re.compile(r"\b(?:led|managed|mentored|supervised)\s+(?:a\s+)?(?:team\s+of\s+)?\d+",
                      re.IGNORECASE)
_IMPROVE_RE = re.compile(
    r"\b(?:increased|reduced|improved|boosted|cut|grew|decreased|optimized)\b[^.\n]*?\d",
    re.IGNORECASE,
)


class InfoExtractor:
    """Extract experience, education and achievement signals from a resume."""

    def __init__(self) -> None:
        self.nlp = ModelManager.get_nlp()

    # --------------------------------------------------------- experience
    def extract_experience(self, text: str) -> Dict:
        years = [int(m) for m in _YEARS_RE.findall(text)]
        return {
            "years_of_experience": max(years) if years else 0,
            "mentions_internship": bool(_INTERN_RE.search(text)),
            "mentions_projects": bool(_PROJECT_RE.search(text)),
        }

    # ---------------------------------------------------------- education
    def extract_education(self, text: str) -> Dict:
        degrees = sorted({m.lower() for m in _DEGREE_RE.findall(text)})
        universities = self._universities(text)
        certs = sorted({m.lower() for m in _CERT_RE.findall(text)})
        return {
            "degrees": degrees,
            "universities": universities,
            "certifications": certs,
            "has_degree": bool(degrees),
            "has_certification": bool(certs),
        }

    def _universities(self, text: str) -> List[str]:
        names = set()
        # spaCy ORG entities that look like institutions
        if self.nlp is not None and self.nlp.has_pipe("ner"):
            try:
                doc = self.nlp(text[:100000])
                for ent in doc.ents:
                    if ent.label_ == "ORG" and re.search(
                        r"University|College|Institute|School", ent.text):
                        names.add(ent.text.strip())
            except Exception:
                pass
        names |= {m.strip() for m in _UNIVERSITY_RE.findall(text)}
        return sorted(names)[:5]

    # ------------------------------------------------------- achievements
    def extract_achievements(self, text: str) -> Dict:
        percents = _PERCENT_RE.findall(text)
        money = _MONEY_RE.findall(text)
        multipliers = _MULTIPLIER_RE.findall(text)
        team = _TEAM_RE.findall(text)
        improvements = _IMPROVE_RE.findall(text)

        highlights: List[str] = []
        for sent in re.split(r"(?<=[.!?])\s+|\n+", text):
            if (_PERCENT_RE.search(sent) or _MONEY_RE.search(sent)
                    or _MULTIPLIER_RE.search(sent) or _TEAM_RE.search(sent)):
                s = sent.strip()
                if 10 <= len(s) <= 220:
                    highlights.append(s)

        count = len(percents) + len(money) + len(multipliers) + len(team)
        return {
            "quantified_count": count,
            "percentages": percents[:10],
            "monetary": money[:10],
            "multipliers": multipliers[:10],
            "leadership_metrics": team[:10],
            "improvement_statements": len(improvements),
            "highlights": highlights[:6],
        }
