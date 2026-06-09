# resume-jd-matcher

Score a resume against a job description and see exactly which skills you're missing — the way an
[ATS](https://en.wikipedia.org/wiki/Applicant_tracking_system) screens you. Runs **fully offline**:
no model download, no API, no data leaving your machine.

![score](https://img.shields.io/badge/match-offline-38bdf8) ![python](https://img.shields.io/badge/python-3.10%2B-blue)

## What it does

- **Match score (0–100)** blending TF-IDF text similarity with skill coverage.
- **Skill-gap analysis** — which skills the job asks for that your resume omits, and which extras
  you bring.
- **Actionable suggestions** to improve keyword coverage.

## How the AI works (no paid dependency)

The "AI" here is classic information retrieval, implemented from scratch in
[`app/tfidf.py`](app/tfidf.py): a TF-IDF vectoriser with smoothed IDF and cosine similarity, plus a
curated skill dictionary with alias and word-boundary matching in [`app/skills.py`](app/skills.py).
That keeps the whole thing deterministic, explainable, and dependency-free — there is no model to
download and nothing to call over the network.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload
# open http://localhost:8000
```

Paste a resume and a job description, hit **Analyze match**, and read the report. Sample inputs live
in [`sample_data/`](sample_data/).

### API

```bash
curl -s localhost:8000/api/match \
  -H 'content-type: application/json' \
  -d '{"resume":"Python and FastAPI engineer","job_description":"Need Python and Docker"}' | jq
```

```json
{
  "score": 47,
  "skill_coverage": 50,
  "text_similarity": 41,
  "matched_skills": ["python"],
  "missing_skills": ["docker"],
  "extra_skills": ["fastapi"],
  "suggestions": ["Add evidence for skills the job asks for but your resume omits: docker."]
}
```

## With Docker

```bash
docker build -t resume-jd-matcher .
docker run --rm -p 8000:8000 resume-jd-matcher
```

## Tests

```bash
pip install -r requirements-dev.txt
pytest -q
```

Covers the tokenizer, cosine edge cases, skill-boundary matching, the scoring blend, and the HTTP
endpoints.

## License

MIT
