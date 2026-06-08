"""
charts.py
---------
Plotly chart builders for the analytics dashboard (Phase 4).

All charts share a professional dark theme. Each function returns a
``plotly.graph_objects.Figure`` and performs no Streamlit rendering, so the
charts are reusable and testable in isolation.
"""

from __future__ import annotations
from typing import Dict, List

import plotly.graph_objects as go
import plotly.express as px

# --- shared dark theme ------------------------------------------------------
BG = "rgba(0,0,0,0)"
FG = "#e6e6e6"
ACCENT = "#4da3ff"
GOOD = "#28a745"
WARN = "#ffc107"
BAD = "#dc3545"


def _layout(fig: go.Figure, height: int = 320, title: str = "") -> go.Figure:
    fig.update_layout(
        height=height, title=title,
        paper_bgcolor=BG, plot_bgcolor=BG,
        font={"color": FG, "size": 13},
        margin=dict(l=20, r=20, t=50 if title else 20, b=20),
    )
    return fig


def _color_for(value: float) -> str:
    return GOOD if value >= 70 else WARN if value >= 45 else BAD


# 1) ATS Score Gauge ---------------------------------------------------------
def score_gauge(score: float) -> go.Figure:
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=score,
        number={"suffix": "/100", "font": {"size": 34}},
        title={"text": "ATS Score", "font": {"size": 18}},
        gauge={
            "axis": {"range": [0, 100], "tickcolor": FG},
            "bar": {"color": _color_for(score)},
            "borderwidth": 0,
            "steps": [
                {"range": [0, 45], "color": "#3a1f22"},
                {"range": [45, 70], "color": "#3a3320"},
                {"range": [70, 100], "color": "#1e3a24"},
            ],
            "threshold": {"line": {"color": "white", "width": 3},
                          "thickness": 0.8, "value": score},
        },
    ))
    return _layout(fig, height=300)


# 2) Skill Match Progress Bars (score components) ---------------------------
def component_bars(components: Dict[str, float],
                   weights: Dict[str, int] = None) -> go.Figure:
    weights = weights or {}
    labels = {
        "semantic_match": "Semantic Match",
        "skill_match": "Skill Match",
        "experience": "Experience",
        "education": "Education",
        "structure": "Structure",
        "achievements": "Achievements",
    }
    keys = list(components.keys())
    names = [f"{labels.get(k, k)}" + (f" ({weights[k]}%)" if k in weights else "")
             for k in keys]
    values = [components[k] for k in keys]
    colors = [_color_for(v) for v in values]
    fig = go.Figure(go.Bar(
        x=values, y=names, orientation="h",
        marker_color=colors, text=[f"{v:.0f}" for v in values],
        textposition="outside",
    ))
    fig.update_xaxes(range=[0, 105], gridcolor="#333")
    fig.update_yaxes(autorange="reversed")
    return _layout(fig, height=340, title="Score Breakdown by Component")


# 3) Resume Strength Radar ---------------------------------------------------
def strength_radar(components: Dict[str, float]) -> go.Figure:
    labels = {
        "semantic_match": "Semantic", "skill_match": "Skills",
        "experience": "Experience", "education": "Education",
        "structure": "Structure", "achievements": "Achievements",
    }
    cats = [labels.get(k, k) for k in components]
    vals = list(components.values())
    cats.append(cats[0]); vals.append(vals[0])
    fig = go.Figure(go.Scatterpolar(
        r=vals, theta=cats, fill="toself",
        fillcolor="rgba(77,163,255,0.25)", line_color=ACCENT,
    ))
    fig.update_layout(
        polar=dict(bgcolor=BG,
                   radialaxis=dict(visible=True, range=[0, 100], gridcolor="#333"),
                   angularaxis=dict(gridcolor="#333")),
        showlegend=False)
    return _layout(fig, height=340, title="Resume Strength Profile")


# 4) Skill Gap Chart ---------------------------------------------------------
def skill_gap_chart(gap: Dict) -> go.Figure:
    found = len(gap["found"])
    missing = len(gap["missing"])
    fig = go.Figure(go.Bar(
        x=["Skills Found", "Skills Missing"],
        y=[found, missing],
        marker_color=[GOOD, BAD],
        text=[found, missing], textposition="outside",
    ))
    fig.update_yaxes(gridcolor="#333")
    return _layout(fig, height=320,
                   title=f"Skill Gap - {gap['coverage_pct']:.0f}% Coverage")


# 5) Resume Section Completeness --------------------------------------------
def section_completeness(sections: Dict[str, bool]) -> go.Figure:
    names = list(sections.keys())
    vals = [100 if sections[n] else 0 for n in names]
    colors = [GOOD if v else BAD for v in vals]
    fig = go.Figure(go.Bar(x=names, y=vals, marker_color=colors))
    fig.update_yaxes(range=[0, 110], gridcolor="#333")
    return _layout(fig, height=320, title="Resume Section Completeness")


# 6) Experience Distribution Chart ------------------------------------------
def experience_distribution(experience: Dict, achievements: Dict) -> go.Figure:
    labels = ["Years of\nExperience", "Internship", "Projects",
              "Quantified\nAchievements", "Leadership\nMetrics"]
    values = [
        min(experience.get("years_of_experience", 0), 10),
        2 if experience.get("mentions_internship") else 0,
        2 if experience.get("mentions_projects") else 0,
        achievements.get("quantified_count", 0),
        len(achievements.get("leadership_metrics", [])),
    ]
    fig = go.Figure(go.Bar(x=labels, y=values, marker_color=ACCENT,
                           text=values, textposition="outside"))
    fig.update_yaxes(gridcolor="#333")
    return _layout(fig, height=320, title="Experience & Impact Signals")


# 7) Keyword Coverage Heatmap ------------------------------------------------
def keyword_heatmap(gap: Dict, max_skills: int = 24) -> go.Figure:
    required = gap["required"][:max_skills]
    if not required:
        return _layout(go.Figure(), height=260,
                       title="Keyword Coverage (no recognizable skills in JD)")
    found = set(gap["found"])
    cols = 6
    rows = (len(required) + cols - 1) // cols
    z, labels = [], []
    for r in range(rows):
        zrow, lrow = [], []
        for c in range(cols):
            idx = r * cols + c
            if idx < len(required):
                sk = required[idx]
                zrow.append(1 if sk in found else 0)
                lrow.append(sk)
            else:
                zrow.append(None); lrow.append("")
        z.append(zrow); labels.append(lrow)
    fig = go.Figure(go.Heatmap(
        z=z, text=labels, texttemplate="%{text}",
        colorscale=[[0, BAD], [1, GOOD]], showscale=False,
        xgap=4, ygap=4, hoverinfo="text",
    ))
    fig.update_xaxes(showticklabels=False)
    fig.update_yaxes(showticklabels=False, autorange="reversed")
    return _layout(fig, height=90 + rows * 55,
                   title="Keyword Coverage Heatmap (green = found, red = missing)")
