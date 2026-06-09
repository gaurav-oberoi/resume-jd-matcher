"""Skill detection.

A curated dictionary of technical skills with their common aliases. Matching
against a known vocabulary (rather than guessing) keeps the gap analysis precise
and explainable, which is what an ATS report needs to be.
"""

from __future__ import annotations

import re

# canonical name -> aliases that should map to it
SKILLS: dict[str, list[str]] = {
    "python": ["python"],
    "javascript": ["javascript", "js"],
    "typescript": ["typescript", "ts"],
    "go": ["go", "golang"],
    "java": ["java"],
    "node.js": ["node.js", "nodejs", "node"],
    "react": ["react", "react.js", "reactjs"],
    "next.js": ["next.js", "nextjs"],
    "vue": ["vue", "vue.js", "vuejs"],
    "angular": ["angular"],
    "django": ["django"],
    "flask": ["flask"],
    "fastapi": ["fastapi"],
    "express": ["express", "express.js"],
    "graphql": ["graphql"],
    "rest": ["rest", "restful"],
    "postgresql": ["postgresql", "postgres"],
    "mysql": ["mysql"],
    "mongodb": ["mongodb", "mongo"],
    "redis": ["redis"],
    "elasticsearch": ["elasticsearch"],
    "aws": ["aws"],
    "gcp": ["gcp"],
    "azure": ["azure"],
    "docker": ["docker"],
    "kubernetes": ["kubernetes", "k8s"],
    "terraform": ["terraform"],
    "ci/cd": ["ci/cd", "cicd"],
    "kafka": ["kafka"],
    "rabbitmq": ["rabbitmq"],
    "microservices": ["microservices", "microservice"],
    "graphql": ["graphql"],
    "sql": ["sql"],
    "git": ["git"],
    "linux": ["linux"],
    "machine learning": ["machine-learning", "ml"],
    "tensorflow": ["tensorflow"],
    "pytorch": ["pytorch"],
}

# Build a reverse lookup once at import time.
_ALIAS_TO_CANONICAL: dict[str, str] = {
    alias: canonical
    for canonical, aliases in SKILLS.items()
    for alias in aliases
}


def extract_skills(text: str) -> set[str]:
    """Return the set of canonical skills mentioned in the text.

    Uses word-boundary matching so "java" does not match inside "javascript"
    and "go" does not match inside "google".
    """
    lowered = text.lower()
    found: set[str] = set()
    for alias, canonical in _ALIAS_TO_CANONICAL.items():
        pattern = r"(?<![a-z0-9])" + re.escape(alias) + r"(?![a-z0-9])"
        if re.search(pattern, lowered):
            found.add(canonical)
    return found
