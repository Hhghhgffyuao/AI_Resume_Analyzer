"""
suggestion_engine.py
--------------------
Gap-driven personalized recommendations (Fix #7 / Phase 5).

Tips are generated from the actual differences between the resume and the
job description: missing required skills (prioritized by how often they appear
in the JD), missing sections, weak experience/education signals and a lack of
quantified achievements. No generic, one-size-fits-all advice.
"""

from __future__ import annotations
from collections import Counter
from typing import Dict, List


class SuggestionEngine:
    """Produce targeted, prioritized resume improvement suggestions."""

    def generate(self, sr: Dict, gap: Dict, jd_text: str, role: str) -> List[str]:
        suggestions: List[str] = []
        jd_lower = jd_text.lower()
        missing = gap["missing"]

        # 1) Missing requirements prioritized by JD frequency -------------
        if missing:
            freq = Counter({m: jd_lower.count(m.lower()) for m in missing})
            ranked = [m for m, _ in freq.most_common()]
            emphasised = [m for m in ranked if freq[m] > 1][:3]
            top = ranked[:3]
            if emphasised:
                names = ", ".join(self._title(s) for s in emphasised)
                verb = "appear" if len(emphasised) > 1 else "appears"
                are = "are" if len(emphasised) > 1 else "is"
                suggestions.append(
                    f"Add experience with {names} - {verb} multiple times in "
                    f"the job description and {are} currently missing from your "
                    f"resume.")
            elif top:
                suggestions.append(
                    f"Add the missing requirement(s) "
                    f"{', '.join(self._title(s) for s in top)}, which the job "
                    f"description explicitly asks for.")

        # 2) Very low relevance -------------------------------------------
        if sr["job_match"] < 35:
            suggestions.append(
                f"This resume is a weak match for {role}. If you have relevant "
                f"experience that is not shown, add it; otherwise target roles "
                f"that fit your actual background.")

        # 3) Weak semantic wording ----------------------------------------
        elif sr["semantic_match"] < 50:
            suggestions.append(
                "Mirror the job description's key phrases and responsibilities "
                "so the overall wording matches more closely.")

        # 4) Experience ----------------------------------------------------
        if sr["components"]["experience"] < 55:
            if sr["experience"]["years_of_experience"] == 0:
                suggestions.append(
                    "State your years of experience explicitly (e.g. "
                    "'3 years of experience in ...').")
            if not sr["experience"]["mentions_projects"]:
                suggestions.append(
                    "Add relevant projects to demonstrate hands-on experience.")

        # 5) Education / certifications -----------------------------------
        if not sr["education"]["has_certification"]:
            suggestions.append(
                f"Consider adding a relevant certification for {role} to "
                f"strengthen your profile.")

        # 6) Missing sections ---------------------------------------------
        for sec in ("Summary", "Projects", "Achievements"):
            if not sr["sections"].get(sec):
                suggestions.append(self._section_tip(sec))

        # 7) Quantified achievements --------------------------------------
        if sr["achievements"]["quantified_count"] < 3:
            suggestions.append(
                "Quantify your accomplishments with concrete metrics "
                "(percentages, revenue, team size).")

        # de-duplicate, keep focused
        seen, out = set(), []
        for s in suggestions:
            if s not in seen:
                seen.add(s)
                out.append(s)
        return out[:8]

    # -------------------------------------------------------------- helpers
    @staticmethod
    def _title(skill: str) -> str:
        special = {"nlp": "NLP", "aws": "AWS", "gcp": "GCP", "sql": "SQL",
                   "ci/cd": "CI/CD", "rest api": "REST API",
                   "power bi": "Power BI", "node.js": "Node.js"}
        return special.get(skill, skill.title())

    @staticmethod
    def _section_tip(section: str) -> str:
        return {
            "Summary": "Add a concise professional summary (2-3 lines) at the "
                       "top tailored to this role.",
            "Projects": "Add a Projects section with 2-3 relevant projects and "
                        "their outcomes.",
            "Achievements": "Add an Achievements section to surface measurable "
                            "wins.",
        }[section]
