"""
skills_db.py
------------
Central skill taxonomy for the AI Resume Analyzer.

Contains:
    * TECHNICAL_SKILLS  - canonical technical skills grouped by category
    * SOFT_SKILLS       - canonical soft skills
    * SKILL_SYNONYMS    - synonym / alias -> canonical skill name
    * SKILL_TO_GROUP    - canonical skill -> high level group (derived)
    * ROLE_PROFILES     - role -> descriptive text + canonical skill set

This taxonomy powers skill extraction, keyword grouping, synonym matching,
and embedding based role detection.
"""

from __future__ import annotations
from typing import Dict, List

# ---------------------------------------------------------------------------
# Technical skills grouped by category (Phase 1.6 - keyword grouping)
# ---------------------------------------------------------------------------
TECHNICAL_SKILLS: Dict[str, List[str]] = {
    "Programming Languages": [
        "python", "java", "c++", "c#", "javascript", "typescript", "go",
        "rust", "kotlin", "swift", "php", "ruby", "scala", "r", "matlab",
    ],
    "Backend Development": [
        "django", "flask", "fastapi", "spring boot", "node.js", "express",
        "rest api", "graphql", "microservices", "grpc",
    ],
    "Frontend Development": [
        "react", "angular", "vue", "next.js", "html", "css", "tailwind",
        "bootstrap", "redux", "sass",
    ],
    "Data Science & ML": [
        "machine learning", "deep learning", "nlp", "computer vision",
        "tensorflow", "pytorch", "scikit-learn", "keras", "pandas", "numpy",
        "xgboost", "neural networks", "transformers", "hugging face",
        "predictive modeling", "feature engineering", "data analysis",
    ],
    "Databases": [
        "sql", "postgresql", "mysql", "mongodb", "redis", "sqlite",
        "oracle", "cassandra", "elasticsearch", "dynamodb",
    ],
    "Cloud & DevOps": [
        "aws", "azure", "gcp", "docker", "kubernetes", "terraform",
        "jenkins", "ci/cd", "ansible", "github actions", "serverless",
        "lambda", "ec2", "s3",
    ],
    "Data Engineering & BI": [
        "spark", "hadoop", "airflow", "kafka", "etl", "tableau", "power bi",
        "data warehouse", "snowflake", "dbt",
    ],
    "Tools & Practices": [
        "git", "github", "jira", "agile", "scrum", "linux", "bash",
        "unit testing", "tdd", "confluence",
    ],
    "Security": [
        "penetration testing", "siem", "firewall", "encryption",
        "vulnerability assessment", "incident response", "network security",
    ],
}

# ---------------------------------------------------------------------------
# Soft skills (Phase 1.3)
# ---------------------------------------------------------------------------
SOFT_SKILLS: List[str] = [
    "communication", "leadership", "teamwork", "problem solving",
    "critical thinking", "time management", "adaptability", "collaboration",
    "creativity", "attention to detail", "analytical", "presentation",
    "mentoring", "stakeholder management", "decision making", "negotiation",
]

# ---------------------------------------------------------------------------
# Synonym / alias map (Phase 1.7) -> canonical skill present in taxonomy
# ---------------------------------------------------------------------------
SKILL_SYNONYMS: Dict[str, str] = {
    "ml": "machine learning",
    "predictive modeling": "machine learning",
    "predictive modelling": "machine learning",
    "statistical modeling": "machine learning",
    "deep neural networks": "deep learning",
    "dnn": "deep learning",
    "natural language processing": "nlp",
    "cv": "computer vision",
    "image processing": "computer vision",
    "js": "javascript",
    "ts": "typescript",
    "reactjs": "react",
    "react.js": "react",
    "nodejs": "node.js",
    "node": "node.js",
    "postgres": "postgresql",
    "k8s": "kubernetes",
    "amazon web services": "aws",
    "google cloud": "gcp",
    "google cloud platform": "gcp",
    "microsoft azure": "azure",
    "continuous integration": "ci/cd",
    "continuous deployment": "ci/cd",
    "powerbi": "power bi",
    "scikit learn": "scikit-learn",
    "sklearn": "scikit-learn",
    "rest": "rest api",
    "restful api": "rest api",
    "apache spark": "spark",
    "apache kafka": "kafka",
    "version control": "git",
    "data analytics": "data analysis",
    "huggingface": "hugging face",
    "pytorch lightning": "pytorch",
}

# ---------------------------------------------------------------------------
# Derived: canonical skill -> group name
# ---------------------------------------------------------------------------
SKILL_TO_GROUP: Dict[str, str] = {}
for _group, _skills in TECHNICAL_SKILLS.items():
    for _s in _skills:
        SKILL_TO_GROUP[_s] = _group
for _s in SOFT_SKILLS:
    SKILL_TO_GROUP[_s] = "Soft Skills"

# Flat list of every canonical technical skill
ALL_TECHNICAL_SKILLS: List[str] = [s for skills in TECHNICAL_SKILLS.values() for s in skills]
ALL_SKILLS: List[str] = ALL_TECHNICAL_SKILLS + SOFT_SKILLS


# ---------------------------------------------------------------------------
# Role profiles for embedding-based role detection (Phase 1 / role_detector)
# Each role has a natural-language description (embedded & compared to the JD)
# and a canonical skill set used for fallback overlap scoring.
# ---------------------------------------------------------------------------
ROLE_PROFILES: Dict[str, dict] = {
    "Software Engineer": {
        "description": (
            "Designs, develops, tests and maintains software applications. "
            "Writes clean code, builds REST APIs and microservices, works "
            "with databases, version control and agile teams."
        ),
        "skills": ["python", "java", "git", "rest api", "microservices",
                   "sql", "docker", "agile", "unit testing", "data structures"],
    },
    "Data Scientist": {
        "description": (
            "Builds machine learning and statistical models to extract "
            "insights from data. Works with Python, pandas, scikit-learn, "
            "deep learning, feature engineering and data visualization."
        ),
        "skills": ["python", "machine learning", "deep learning", "pandas",
                   "numpy", "scikit-learn", "sql", "data analysis",
                   "feature engineering", "tensorflow"],
    },
    "Data Analyst": {
        "description": (
            "Analyzes datasets to produce dashboards and reports. Uses SQL, "
            "Excel, Tableau or Power BI and statistics to support business "
            "decisions and visualize key metrics."
        ),
        "skills": ["sql", "tableau", "power bi", "data analysis", "python",
                   "excel", "data warehouse", "etl", "statistics"],
    },
    "Machine Learning Engineer": {
        "description": (
            "Builds and deploys machine learning systems to production. "
            "Combines deep learning frameworks with MLOps, data pipelines, "
            "Docker and cloud platforms."
        ),
        "skills": ["python", "tensorflow", "pytorch", "machine learning",
                   "deep learning", "docker", "kubernetes", "ci/cd",
                   "feature engineering", "aws"],
    },
    "Web Developer": {
        "description": (
            "Builds responsive websites and web applications using HTML, "
            "CSS, JavaScript and modern frameworks such as React, with "
            "backend APIs and databases."
        ),
        "skills": ["html", "css", "javascript", "react", "node.js",
                   "rest api", "git", "typescript", "mongodb", "tailwind"],
    },
    "DevOps Engineer": {
        "description": (
            "Automates build, deployment and infrastructure using CI/CD, "
            "Docker, Kubernetes, Terraform and cloud platforms while "
            "monitoring reliability and security."
        ),
        "skills": ["docker", "kubernetes", "ci/cd", "terraform", "aws",
                   "jenkins", "linux", "ansible", "bash", "github actions"],
    },
    "Business Analyst": {
        "description": (
            "Gathers requirements and bridges business and technical teams. "
            "Documents processes, analyzes data and supports decisions with "
            "reports and stakeholder management."
        ),
        "skills": ["data analysis", "sql", "agile", "stakeholder management",
                   "communication", "power bi", "tableau", "jira"],
    },
    "Cloud Engineer": {
        "description": (
            "Designs and manages cloud infrastructure on AWS, Azure or GCP "
            "using infrastructure as code, containers, networking and "
            "security best practices."
        ),
        "skills": ["aws", "azure", "gcp", "terraform", "kubernetes", "docker",
                   "ci/cd", "linux", "serverless", "lambda"],
    },
    "Cybersecurity Analyst": {
        "description": (
            "Protects systems and networks from threats. Performs "
            "vulnerability assessment, penetration testing, incident "
            "response and monitors security with SIEM tools."
        ),
        "skills": ["network security", "penetration testing", "siem",
                   "firewall", "encryption", "vulnerability assessment",
                   "incident response", "linux", "python"],
    },
    "UI/UX Designer": {
        "description": (
            "Designs user interfaces and experiences. Creates wireframes "
            "and prototypes, runs user research and usability testing, and "
            "builds design systems."
        ),
        "skills": ["figma", "wireframing", "prototyping", "user research",
                   "usability testing", "html", "css", "design systems"],
    },
}

ROLE_NAMES: List[str] = list(ROLE_PROFILES.keys())
