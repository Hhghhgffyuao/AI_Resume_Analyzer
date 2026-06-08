"""
role_detector.py
----------------
Confidence-aware, embedding-based role detection (Fix #3).

Instead of always forcing the closest role, the detector now:
  * computes a confidence for the best-matching role, and
  * if confidence is below a threshold (40%), returns a 'Custom Role' result
    with the title extracted from the job description, rather than a wrong
    forced category (e.g. classifying 'Senior Cloud Dragon Wrangler' as
    'DevOps Engineer').
"""

from __future__ import annotations
import re
from typing import Dict, List

from data.skills_db import ROLE_PROFILES, ROLE_NAMES
from analyzer.semantic_matcher import SemanticMatcher
from analyzer.skill_extractor import SkillExtractor

CONFIDENCE_THRESHOLD = 0.40  # below this -> Custom Role

# words that often appear in a job title line
_TITLE_HINT = re.compile(
    r"(engineer|developer|analyst|scientist|manager|designer|architect|"
    r"administrator|consultant|specialist|lead|officer|wrangler|handler|"
    r"coordinator|director|intern)", re.IGNORECASE)


class RoleDetector:
    def __init__(self, matcher: SemanticMatcher = None,
                 extractor: SkillExtractor = None) -> None:
        self.matcher = matcher or SemanticMatcher()
        self.extractor = extractor or SkillExtractor()

    # ----------------------------------------------------------------- API
    def detect(self, jd_text: str, top_k: int = 3) -> Dict:
        jd_skills = set(self.extractor.extract_skills(jd_text)["technical"])

        ranking: List[dict] = []
        for role in ROLE_NAMES:
            profile = ROLE_PROFILES[role]
            sem = self.matcher.text_similarity(jd_text, profile["description"])
            role_skills = set(profile["skills"])
            overlap = (len(jd_skills & role_skills) / len(role_skills)
                       if role_skills else 0.0)
            score = 0.55 * sem + 0.45 * overlap
            ranking.append({"role": role, "score": round(score, 4),
                            "semantic": round(sem, 4),
                            "skill_overlap": round(overlap, 4)})
        ranking.sort(key=lambda r: r["score"], reverse=True)

        best = ranking[0]
        confidence = round(best["score"], 3)  # raw blended score as confidence
        detected_title = self.detect_title(jd_text)

        if confidence < CONFIDENCE_THRESHOLD:
            return {
                "role": "Custom Role",
                "is_custom": True,
                "detected_title": detected_title,
                "confidence": confidence,
                "message": "No closely matching role category found.",
                "ranking": ranking[:top_k],
            }
        return {
            "role": best["role"],
            "is_custom": False,
            "detected_title": detected_title,
            "confidence": confidence,
            "message": "",
            "ranking": ranking[:top_k],
        }

    # -------------------------------------------------------- title extract
    def detect_title(self, jd_text: str) -> str:
        """Best-effort job title from the JD (first title-like short line)."""
        lines = [l.strip(" \"'\t") for l in jd_text.splitlines() if l.strip()]
        for line in lines[:5]:
            # explicit "Title:"/"Position:" prefix
            m = re.match(r"(?:job title|title|position|role)\s*[:\-]\s*(.+)",
                         line, re.IGNORECASE)
            if m:
                return m.group(1).strip()[:60]
        for line in lines[:5]:
            words = line.split()
            if 1 <= len(words) <= 8 and _TITLE_HINT.search(line):
                return line[:60]
        # fallback: first short line
        if lines:
            first = lines[0]
            return first[:60] if len(first.split()) <= 10 else "Unspecified Role"
        return "Unspecified Role"
