# Millpond — AI HR Agent

> Hiring teams get flooded with resumes and spend hours finding the few candidates worth talking to. Millpond turns a job description into an editable rubric, screens batches of resumes with verifiable evidence, and generates ready-to-publish job postings.

## Recruiter Workflow
1. **Paste JD & Edit Rubric**: Extract a structured rubric (must-haves, nice-to-haves, min years, weights 1–10) and adjust weights before screening.
2. **Bulk Upload**: Drop `.pdf`, `.docx`, `.txt`, or `.zip` batches. Scanned PDFs are flagged clearly; one bad file never crashes the batch.
3. **Two-Pass LangGraph Screening**:
   - **Pass 1 (Triage)**: `llama-3.1-8b-instant` triages every resume quickly.
   - **Pass 2 (Deep Review)**: `llama-3.3-70b-versatile` rescores only the top 10 and generates tailored interview questions.
4. **Anti-Hallucination & Bias Safety**:
   - Every evidence quote is verified against the raw resume text in Python; unverifiable quotes are dropped.
   - Scoring receives a PII/demographic-redacted resume (`redact_resume`), with prompt-injection detection (`detect_prompt_injection`) and an **Anonymised view** toggle in the UI.
5. **Recruiter Actions**: Filter by score, verdict, skill chips, years, location, or notice period; shortlist/star/reject; add notes; compare 2 candidates side-by-side; copy outreach emails; export CSV or 1-page PDF.
6. **Job Posting & Platform Picks**: Generate an inclusive-language-checked posting scored for clarity and rubric coverage, plus India- & seniority-aware platform recommendations (`Instahyre`, `LinkedIn`, `Wellfound`, `Naukri`, `Internshala`, `GitHub/HN`).

## Architecture

```mermaid
flowchart LR
    UI["index.html (Single-File UI + Pond Ripple Canvas)"] <-->|REST + NDJSON Stream| API["app.py (FastAPI)"]
    API --> DB["db.py (SQLite Sessions & Notes)"]
    API --> PARSE["parsers.py (PDF/DOCX/TXT/ZIP)"]
    API --> PIPE["pipeline.py (LangGraph)"]
    PIPE --> SEC["security.py (Redact, Injection, Evidence Verify, Dedupe)"]
    PIPE --> LLM["llm.py (Groq 70B -> Groq 8B -> Gemini Fallback)"]
```

## Rate-Limit & Reliability Strategy
- **Per-model structured fallback**: `.with_structured_output(Schema)` is applied to **each** model before `.with_fallbacks()`, guaranteeing valid Pydantic v2 output across `llama-3.3-70b-versatile` -> `llama-3.1-8b-instant` -> optional `gemini-2.0-flash`.
- **Concurrency & Backoff**: `asyncio.Semaphore(2)` + exponential backoff on `429`s with live `"Waiting for quota, retrying in Ns"` stream updates.
- **SQLite Cache**: Keyed by `sha256(mode + rubric + resume_text)` so retries and re-runs never waste quota.
- **Demo Mode**: One click runs 12 synthetic edge-case resumes from precomputed cached results.

## Quickstart
```bash
pip install -r requirements.txt
cp _.env.example .env   # add GROQ_API_KEY (optional GEMINI_API_KEY)
uvicorn app:app
```
Open `http://127.0.0.1:8000` (or click **Try demo (12 resumes)** with no API key).

## Limitations
- Scanned/image-only PDFs are detected and flagged rather than OCR'd.
- Automated Chrome DevTools browser pass was skipped on this host because Chrome remote debugging (`DevToolsActivePort`) was not enabled; HTTP/NDJSON/export endpoints are covered by `pytest`.
