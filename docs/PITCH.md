# Millpond — 3-Minute Hackathon Pitch

## Why We Built It This Way
Most AI resume screeners are black-box wrappers that hallucinate skills, fall for keyword stuffing or prompt injections, and break on free-tier rate limits. We designed Millpond around how recruiters actually work:
1. **Editable Rubric**: Recruiters control the weights before screening; Python does the weighted math, while the LLM only judges evidence.
2. **Verified Evidence**: Every quote the LLM cites is checked against the original resume in code—unverifiable quotes are dropped and flagged.
3. **Human-Review Flag & Anonymised View**: Thin evidence, prompt injections, and duplicates trigger `Needs review`, while bias redaction + Anonymised view keep decisions fair.

## 5-Slide Outline
1. **The Problem**: Hundreds of resumes, 6 seconds per scan, black-box AI tools nobody trusts.
2. **Meet Millpond**: Calm "still pond" UI—paste JD, edit rubric, drop PDF/DOCX/ZIPs, watch **How it decided** stream live.
3. **Under the Hood**: LangGraph two-pass screening (`8B` triage -> `70B` top-10 deep review) + `.with_structured_output()` before `.with_fallbacks()` + SQLite cache.
4. **Trust & Safety**: Evidence quote verification, PII/college-prestige redaction, prompt-injection defense, duplicate detection.
5. **End-to-End Recruiter Suite**: Side-by-side compare, outreach drafts, CSV/PDF export, and India-aware job posting + platform recommendations.

## 3-Minute Demo Script
- **0:00–0:35 (Hook)**: "Recruiters spend hours reading keyword-stuffed resumes. Watch Millpond screen 12 tricky candidates in seconds—and show its receipts."
- **0:35–1:30 (Core Screening)**: Click **Try demo (12 resumes)**. Point out the **How it decided** stream, scanned PDF catch, and **Ananya Sharma (95)** with **5/5 Verified evidence** quotes.
- **1:30–2:15 (Edge Cases & Fairness)**: Show **Neha Kapoor** (prompt injection ignored), **Arjun Verma** (keyword stuffer caught), **Ananya S.** (duplicate flagged), and toggle **Anonymised view**.
- **2:15–3:00 (Recruiter Tools & Job Posting)**: Compare two candidates, export 1-page PDF, switch to **Job posting**, show clarity score, rubric coverage, and India-aware platform blurbs.

## Likely Judge Q&A
- **Q: How do you prevent LLM hallucinations?** Every criterion quote is verified via normalized + fuzzy substring matching in `security.py`; unverified quotes are stripped.
- **Q: What happens if Groq hits 429 rate limits?** `Semaphore(2)`, exponential backoff with live UI status, SQLite caching, and structured `.with_fallbacks()` to `8B` and Gemini.
- **Q: Why two-pass screening?** Triaging 50 resumes with `8B` is fast and cheap; spending `70B` tokens only on the top 10 keeps latency and quota low without sacrificing shortlist quality.
