"""Scores a resume against a job description and explains the gaps."""

from __future__ import annotations

from dataclasses import dataclass, field

from . import skills
from .tfidf import TfidfModel, cosine_similarity

# How much each signal contributes to the headline score. Skill coverage is the
# thing recruiters and ATS filters care about most, so it carries more weight
# than raw text similarity.
_SKILL_WEIGHT = 0.65
_TEXT_WEIGHT = 0.35


@dataclass
class MatchResult:
    score: int  # 0-100 overall fit
    text_similarity: int  # 0-100 tf-idf cosine
    skill_coverage: int  # 0-100 share of JD skills present in the resume
    matched_skills: list[str] = field(default_factory=list)
    missing_skills: list[str] = field(default_factory=list)
    extra_skills: list[str] = field(default_factory=list)
    suggestions: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "score": self.score,
            "text_similarity": self.text_similarity,
            "skill_coverage": self.skill_coverage,
            "matched_skills": self.matched_skills,
            "missing_skills": self.missing_skills,
            "extra_skills": self.extra_skills,
            "suggestions": self.suggestions,
        }


def match(resume: str, job_description: str) -> MatchResult:
    """Compare a resume to a job description and return a structured report."""
    resume = resume.strip()
    job_description = job_description.strip()
    if not resume or not job_description:
        raise ValueError("both resume and job_description are required")

    model = TfidfModel([resume, job_description])
    text_sim = cosine_similarity(
        model.transform(resume), model.transform(job_description)
    )

    resume_skills = skills.extract_skills(resume)
    jd_skills = skills.extract_skills(job_description)

    matched = sorted(resume_skills & jd_skills)
    missing = sorted(jd_skills - resume_skills)
    extra = sorted(resume_skills - jd_skills)

    coverage = len(matched) / len(jd_skills) if jd_skills else 0.0
    overall = _SKILL_WEIGHT * coverage + _TEXT_WEIGHT * text_sim

    return MatchResult(
        score=round(overall * 100),
        text_similarity=round(text_sim * 100),
        skill_coverage=round(coverage * 100),
        matched_skills=matched,
        missing_skills=missing,
        extra_skills=extra,
        suggestions=_suggestions(missing, coverage),
    )


def _suggestions(missing: list[str], coverage: float) -> list[str]:
    tips: list[str] = []
    if missing:
        shown = ", ".join(missing[:8])
        tips.append(f"Add evidence for skills the job asks for but your resume omits: {shown}.")
    if coverage < 0.5:
        tips.append("Mirror the job description's wording for the tools you have used — ATS filters match on exact keywords.")
    if not tips:
        tips.append("Strong keyword coverage. Focus on quantifying impact (numbers, scale, outcomes).")
    return tips
