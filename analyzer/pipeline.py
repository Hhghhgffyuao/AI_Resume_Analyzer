"""
pipeline.py
-----------
Orchestration facade producing the full analysis (Fixes #1-#9).

Returns three separated scores (resume quality, job match, ATS compatibility),
a prominent semantic-match readout, a phrase-level skill gap (required /
detected / missing), a recruiter assessment, a hiring decision, strengths,
weaknesses, a narrative feedback paragraph and personalized tips.

NOTE: This facade and info_extractor.py are additions to the requested folder
structure that compose the requested modules with cleaner separation.
"""

from __future__ import annotations
import re
from collections import Counter
from typing import Dict, List, Optional

from analyzer.semantic_matcher import SemanticMatcher
from analyzer.skill_extractor import SkillExtractor
from analyzer.info_extractor import InfoExtractor
from analyzer.role_detector import RoleDetector
from analyzer.ats_scorer import ATSScorer, semantic_label
from analyzer.suggestion_engine import SuggestionEngine

# Hiring decision bands on the ATS Compatibility score (Fix #8)
DECISION_BANDS = [
    (80, "Highly Recommended", "#1e8e3e"),
    (65, "Recommended", "#34a853"),
    (40, "Consider", "#f9ab00"),
    (20, "Weak Match", "#e8710a"),
    (0,  "Not Recommended", "#d93025"),
]

# Skills that signal reporting/dashboard work (for recruiter strengths)
_REPORTING = {"tableau", "power bi", "business intelligence", "data analysis",
              "data analytics", "excel"}


def decision_for(score: float):
    for threshold, label, color in DECISION_BANDS:
        if score >= threshold:
            return {"label": label, "color": color}
    return {"label": "Not Recommended", "color": "#d93025"}


def match_confidence_label(job_match: float) -> str:
    if job_match < 25:
        return "Very Low"
    if job_match < 45:
        return "Low"
    if job_match < 65:
        return "Moderate"
    if job_match < 80:
        return "High"
    return "Very High"


class ResumeAnalysisPipeline:
    def __init__(self) -> None:
        self.matcher = SemanticMatcher()
        self.skills = SkillExtractor()
        self.info = InfoExtractor()
        self.role_detector = RoleDetector(self.matcher, self.skills)
        self.scorer = ATSScorer(self.matcher, self.skills, self.info)
        self.suggester = SuggestionEngine()

    # ----------------------------------------------------------------- run
    def analyze(self, resume_text: str, jd_text: str,
                role: Optional[str] = None) -> Dict:
        # 1) role (confidence-aware)
        if role:
            role_info = {"role": role, "is_custom": False,
                         "detected_title": role, "confidence": 1.0,
                         "message": "", "ranking": []}
        else:
            role_info = self.role_detector.detect(jd_text)

        # 2) separated scores
        sr = self.scorer.score(resume_text, jd_text)

        # 3) phrase-level skill gap for display (Fix #4)
        gap = self._requirement_gap(resume_text, jd_text,
                                    role_info.get("detected_title", ""))

        # 4) strengths / weaknesses
        strengths = self._strengths(sr, gap)
        weaknesses = self._weaknesses(sr, gap)

        # 5) recruiter assessment + decision (Fix #5, #8)
        decision = decision_for(sr["ats_compatibility"])
        recruiter = self._recruiter(sr, gap, decision)

        # 6) suggestions + narrative feedback (Fix #7)
        role_label = (role_info.get("detected_title", "this role")
                      if role_info.get("is_custom") else role_info["role"])
        suggestions = self.suggester.generate(sr, gap, jd_text, role_label)
        narrative = self._narrative(sr, gap, role_info)

        return {
            "engine": "transformer" if self.matcher.using_transformers else "tfidf-fallback",
            "role": role_info,
            # three separated scores (Fix #1)
            "resume_quality": sr["resume_quality"],
            "job_match": sr["job_match"],
            "ats_compatibility": sr["ats_compatibility"],
            # semantic visibility (Fix #6)
            "semantic_match": sr["semantic_match"],
            "semantic_label": sr["semantic_label"],
            "penalty_multiplier": sr["penalty_multiplier"],
            # decision (Fix #8) + recruiter (Fix #5)
            "decision": decision,
            "match_confidence": match_confidence_label(sr["job_match"]),
            "recruiter": recruiter,
            # detail
            "components": sr["components"],
            "quality_breakdown": sr["quality_breakdown"],
            "sections": sr["sections"],
            "skill_gap": gap,
            "skills_grouped": self.skills.group_skills(
                sr["resume_skills"]["technical"]),
            "experience": sr["experience"],
            "education": sr["education"],
            "achievements": sr["achievements"],
            "strengths": strengths,
            "weaknesses": weaknesses,
            "narrative": narrative,
            "suggestions": suggestions,
        }

    # ---------------------------------------------- phrase-level skill gap
    def _requirement_gap(self, resume_text: str, jd_text: str,
                         title: str) -> Dict:
        required = self.skills.extract_phrases(jd_text)
        detected = self.skills.extract_phrases(resume_text)

        # drop phrases that are just the job title words
        title_words = set(title.lower().split())
        required = [r for r in required
                    if not set(r.split()).issubset(title_words)]

        det_set = set(detected)
        found, missing = [], []
        for req in required:
            if req in det_set or self._semantically_present(req, detected):
                found.append(req)
            else:
                missing.append(req)
        coverage = round(len(found) / len(required) * 100, 1) if required else 0.0
        return {
            "required": required,
            "detected": detected,
            "found": found,
            "missing": missing,
            "coverage_pct": coverage,
            "gap_pct": round(100 - coverage, 1),
        }

    def _semantically_present(self, phrase: str, candidates: List[str],
                              threshold: float = 0.62) -> bool:
        if not candidates:
            return False
        matches = self.matcher.phrase_matches(phrase, candidates, threshold)
        return bool(matches)

    # --------------------------------------------------------- strengths
    def _strengths(self, sr: Dict, gap: Dict) -> List[str]:
        out: List[str] = []
        grouped = self.skills.group_skills(sr["resume_skills"]["technical"])
        for grp, sk in grouped.items():
            if len(sk) >= 3:
                out.append(f"Strong {grp} background ({len(sk)} skills).")
        if sr["quality_breakdown"]["structure"] >= 80:
            out.append("Well-structured, ATS-friendly resume layout.")
        if sr["achievements"]["quantified_count"] >= 3:
            out.append("Excellent quantified, measurable achievements.")
        present = set(sr["resume_skills"]["technical"])
        if present & _REPORTING:
            out.append("Strong reporting and dashboard experience.")
        if sr["experience"]["years_of_experience"] >= 3:
            out.append(f"Solid experience "
                       f"({sr['experience']['years_of_experience']}+ years).")
        return out[:6] or ["Resume quality signals are limited."]

    # -------------------------------------------------------- weaknesses
    def _weaknesses(self, sr: Dict, gap: Dict) -> List[str]:
        out: List[str] = []
        if gap["missing"]:
            shown = ", ".join(m.title() for m in gap["missing"][:4])
            out.append(f"Missing required skills: {shown}"
                       + (" ..." if len(gap["missing"]) > 4 else "") + ".")
        if sr["job_match"] < 30:
            out.append("Very low relevance to the target role.")
        if sr["semantic_match"] < 30:
            out.append("Resume wording does not match the job description.")
        if not sr["education"]["has_certification"]:
            out.append("No relevant certifications listed.")
        if sr["achievements"]["quantified_count"] < 3:
            out.append("Few quantified achievements.")
        return out[:6] or ["No major weaknesses detected."]

    # ------------------------------------------------- recruiter (Fix #5)
    def _recruiter(self, sr: Dict, gap: Dict, decision: Dict) -> Dict:
        strengths = self._strengths(sr, gap)
        concerns: List[str] = []
        for miss in gap["missing"][:4]:
            concerns.append(f"No {miss} experience")
        if not sr["education"]["has_certification"]:
            concerns.append("No relevant certifications")
        if sr["job_match"] < 30:
            concerns.append("No relevant domain expertise")
        if not concerns:
            concerns = ["Minor gaps only - largely aligned with the role."]
        return {
            "strengths": strengths[:4],
            "concerns": concerns[:5],
            "recommendation": decision["label"],
            "match_confidence": match_confidence_label(sr["job_match"]),
        }

    # ----------------------------------------------- narrative (Fix #7)
    def _narrative(self, sr: Dict, gap: Dict, role_info: Dict) -> str:
        grouped = self.skills.group_skills(sr["resume_skills"]["technical"])
        top_area = max(grouped, key=lambda g: len(grouped[g])) if grouped else None
        strength_clause = (f"strong {top_area.lower()} experience"
                           if top_area else "a professionally written profile")
        miss = [m for m in gap["missing"][:3]]
        if sr["job_match"] >= 65:
            return (f"The resume is a strong match for the target role, with "
                    f"{strength_clause} and good coverage of the required "
                    f"skills. Minor refinements aside, it is well aligned.")
        if miss:
            miss_clause = ", ".join(miss)
            return (f"The resume demonstrates {strength_clause}, but lacks the "
                    f"domain-specific skills required by the target role. "
                    f"Consider highlighting experience related to {miss_clause}"
                    f", or similar responsibilities, if applicable.")
        return (f"The resume shows {strength_clause}, but its overall relevance "
                f"to the target role is limited. Tailor the content to the job "
                f"description to improve the match.")
