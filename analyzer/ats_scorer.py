"""
ats_scorer.py
-------------
Smart, multi-component scoring with SEPARATED quality and job-match
(Fixes #1, #2, #6, #9).

Three independent scores are produced:

    Resume Quality Score    - how well the resume is written (JD-independent)
    Job Match Score         - how relevant the resume is to THIS job
    ATS Compatibility Score - final score, gated by semantic relevance

Key rule (Fix #2): a beautifully formatted but unrelated resume can have a
high Resume Quality Score yet MUST receive a low ATS Compatibility Score,
because the compatibility score is dominated by job match and is multiplied
down when the semantic relevance is low.
"""

from __future__ import annotations
import re
from typing import Dict, List

from analyzer.semantic_matcher import SemanticMatcher
from analyzer.skill_extractor import SkillExtractor
from analyzer.info_extractor import InfoExtractor

SECTION_PATTERNS = {
    "Contact": r"(email|e-mail|phone|mobile|linkedin|github)",
    "Summary": r"(summary|objective|profile|about)",
    "Experience": r"(experience|employment|work history|career)",
    "Education": r"(education|degree|university|college|academic)",
    "Skills": r"(skills|technical skills|competenc|technologies)",
    "Projects": r"(projects?|portfolio)",
    "Certifications": r"(certification|certificate|certified|licen[sc]e)",
    "Achievements": r"(achievement|award|honou?r|accomplishment)",
}

# Resume-quality weights (JD-independent)
QUALITY_WEIGHTS = {
    "structure": 0.25,
    "achievements": 0.20,
    "experience_presence": 0.20,
    "education_presence": 0.15,
    "skill_richness": 0.20,
}

# Job-match weights (JD-dependent)
MATCH_WEIGHTS = {"semantic": 0.5, "skill_coverage": 0.5}

# ATS compatibility blend (job match dominates) + semantic penalty thresholds
COMPAT_QUALITY_W = 0.30
COMPAT_MATCH_W = 0.70

_JD_YEARS_RE = re.compile(r"(\d{1,2})\s*\+?\s*(?:years?|yrs?)", re.IGNORECASE)


def semantic_label(pct: float) -> str:
    if pct < 15:
        return "Very Weak Match"
    if pct < 30:
        return "Weak Match"
    if pct < 50:
        return "Moderate Match"
    if pct < 70:
        return "Good Match"
    return "Strong Match"


class ATSScorer:
    """Compute separated quality / match / compatibility scores."""

    def __init__(self, matcher: SemanticMatcher = None,
                 skill_extractor: SkillExtractor = None,
                 info_extractor: InfoExtractor = None) -> None:
        self.matcher = matcher or SemanticMatcher()
        self.skills = skill_extractor or SkillExtractor()
        self.info = info_extractor or InfoExtractor()

    # ------------------------------------------------------------- scoring
    def score(self, resume_text: str, jd_text: str) -> Dict:
        resume_skills = self.skills.extract_skills(resume_text)
        jd_skills = self.skills.extract_skills(jd_text)
        experience = self.info.extract_experience(resume_text)
        education = self.info.extract_education(resume_text)
        achievements = self.info.extract_achievements(resume_text)
        sections = self._sections(resume_text)

        # ---- raw signals --------------------------------------------------
        semantic = round(self.matcher.text_similarity(resume_text, jd_text) * 100, 1)
        skill_cov = self._skill_coverage(resume_skills, jd_skills)

        # ---- 1) RESUME QUALITY (JD-independent) --------------------------
        q = {
            "structure": self._structure(sections),
            "achievements": self._achievements(achievements),
            "experience_presence": self._experience_presence(experience),
            "education_presence": self._education_presence(education),
            "skill_richness": self._skill_richness(resume_skills),
        }
        resume_quality = round(sum(q[k] * QUALITY_WEIGHTS[k] for k in q))

        # ---- 2) JOB MATCH (JD-dependent) ---------------------------------
        job_match = round(semantic * MATCH_WEIGHTS["semantic"] +
                          skill_cov * MATCH_WEIGHTS["skill_coverage"])

        # ---- 3) ATS COMPATIBILITY (gated by relevance) -------------------
        base = COMPAT_QUALITY_W * resume_quality + COMPAT_MATCH_W * job_match
        multiplier = self._relevance_multiplier(semantic, skill_cov)
        ats_compatibility = round(base * multiplier)

        # detailed components retained for charts / radar
        components = {
            "semantic_match": round(semantic),
            "skill_match": round(skill_cov),
            "experience": self._experience_relevance(experience, jd_text),
            "education": self._education_relevance(education, jd_text),
            "structure": round(q["structure"]),
            "achievements": round(q["achievements"]),
        }

        return {
            "resume_quality": resume_quality,
            "job_match": job_match,
            "ats_compatibility": ats_compatibility,
            "semantic_match": round(semantic),
            "semantic_label": semantic_label(semantic),
            "penalty_multiplier": multiplier,
            "skill_coverage": round(skill_cov),
            "quality_breakdown": {k: round(v) for k, v in q.items()},
            "components": components,
            "sections": sections,
            "resume_skills": resume_skills,
            "jd_skills": jd_skills,
            "experience": experience,
            "education": education,
            "achievements": achievements,
        }

    # ------------------------------------------------- relevance multiplier
    def _relevance_multiplier(self, semantic: float, skill_cov: float) -> float:
        """Fix #2: penalize low semantic relevance. A high skill coverage is
        strong evidence of relevance and 'rescues' the score so that genuine
        matches are not unfairly penalized on the lexical fallback engine."""
        if semantic < 15:
            mult = 0.30
        elif semantic < 30:
            mult = 0.50
        else:
            mult = 1.0
        if skill_cov >= 75:
            mult = 1.0
        elif skill_cov >= 50:
            mult = max(mult, 0.90)
        return mult

    # ------------------------------------------------------ quality signals
    def _structure(self, sections: Dict[str, bool]) -> float:
        core = ["Contact", "Experience", "Education", "Skills"]
        core_score = sum(sections[c] for c in core) / len(core) * 70
        extra = ["Summary", "Projects", "Certifications", "Achievements"]
        extra_score = sum(sections[e] for e in extra) / len(extra) * 30
        return round(core_score + extra_score, 1)

    def _achievements(self, achievements: Dict) -> float:
        return round(min(achievements["quantified_count"] / 5, 1.0) * 100, 1)

    def _experience_presence(self, experience: Dict) -> float:
        score = min(experience["years_of_experience"], 5) / 5 * 70
        if experience["mentions_internship"]:
            score += 15
        if experience["mentions_projects"]:
            score += 15
        return round(min(score, 100), 1)

    def _education_presence(self, education: Dict) -> float:
        score = 0.0
        if education["has_degree"]:
            score += 70
        if education["has_certification"]:
            score += 25
        if education["universities"]:
            score += 5
        return round(min(score, 100), 1)

    def _skill_richness(self, resume_skills: Dict) -> float:
        n = len(set(resume_skills["technical"]))
        return round(min(n / 10, 1.0) * 100, 1)  # 10+ distinct skills = full

    # ------------------------------------------------------- match signals
    def _skill_coverage(self, resume_skills: Dict, jd_skills: Dict) -> float:
        required = set(jd_skills["technical"]) | set(jd_skills["soft"])
        if not required:
            return 0.0  # JD lists no recognizable taxonomy skills
        present = set(resume_skills["technical"]) | set(resume_skills["soft"])
        return round(len(required & present) / len(required) * 100, 1)

    def _experience_relevance(self, experience: Dict, jd_text: str) -> float:
        req = [int(y) for y in _JD_YEARS_RE.findall(jd_text)]
        required_years = min(req) if req else 0
        have = experience["years_of_experience"]
        if required_years:
            return round(min(have / required_years, 1.0) * 100, 1)
        return round(min(have, 5) / 5 * 100, 1)

    def _education_relevance(self, education: Dict, jd_text: str) -> float:
        wants = bool(re.search(r"\b(degree|bachelor|master|phd|b\.?s\.?|m\.?s\.?)\b",
                               jd_text, re.IGNORECASE))
        if not wants:
            return 100.0 if education["has_degree"] else 60.0
        return 100.0 if education["has_degree"] else 30.0

    # ------------------------------------------------------------ sections
    def _sections(self, text: str) -> Dict[str, bool]:
        low = text.lower()
        return {name: bool(re.search(pat, low))
                for name, pat in SECTION_PATTERNS.items()}
