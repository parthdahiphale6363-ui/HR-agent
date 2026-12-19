# Millpond Self-Test & QA Report

## Fix Loop Log
1. **Scanned/0-page PDF detection (`parsers.py`)**:
   - **What broke**: `test_parsing_txt_pdf_docx_and_scanned` failed when a blank PDF had 0 pages (`len(reader.pages) == 0`).
   - **Root cause**: `if len(reader.pages) > 0 and len(text) < 40` skipped empty 0-page PDFs.
   - **Fix**: Changed condition to `if len(text) < 40` in `parsers.py`.
   - **Covering test**: `test_parsing_txt_pdf_docx_and_scanned`.
2. **Partial-duplicate resume detection (`security.py`)**:
   - **What broke**: `test_ranking_precision_at_3_and_duplicates` did not flag `ananya_s_duplicate.txt` against `ananya_sharma.txt`.
   - **Root cause**: `ananya_s_duplicate.txt` is a truncated version of `ananya_sharma.txt`, lowering Jaccard (`|A∩B|/|A∪B|`) to ~0.40 despite ~90% content overlap.
   - **Fix**: Added overlap coefficient `|A∩B|/min(|A|,|B|)` (`sim = max(jaccard, overlap) >= 0.50`) in `security.py`.
   - **Covering test**: `test_ranking_precision_at_3_and_duplicates`.

## Automated Test Suite Results (2 Consecutive Runs)
Command: `python -m pytest -v` (Run 1: 8 passed in 3.61s; Run 2: 8 passed in 3.09s)

| Test | Scope | Result |
|---|---|---|
| `test_parsing_txt_pdf_docx_and_scanned` | TXT, DOCX, PDF, scanned PDF, 10MB limit | PASS |
| `test_zip_safety_path_traversal` | Zip-slip (`../`, `/etc`, `C:\`) blocked + valid extraction | PASS |
| `test_ranking_precision_at_3_and_duplicates` | Precision@3 = 1.0, switcher > stuffer, duplicate flagged | PASS |
| `test_evidence_verification_and_weighted_math` | Fuzzy quote check + Python weighted score | PASS |
| `test_prompt_injection_detection` | Instruction payload flagged, clean resume unflagged | PASS |
| `test_bias_swap_redaction_equivalence` | Name/gender/college prestige redacted identically | PASS |
| `test_mocked_429_backoff_and_cache` | SQLite cache hit + 429 exponential backoff + `on_wait` | PASS |
| `test_api_xss_and_no_key_leakage` | HTML escaping, no `GROQ_API_KEY` in `/api/health`, demo + CSV/PDF | PASS |

## Metrics & Limitations
- **Precision@3 (synthetic demo benchmark)**: `1.00` (3/3 top picks are `strong`).
- **Browser E2E pass**: Automated Chrome DevTools connection failed (`DevToolsActivePort` not enabled on host); all HTTP/NDJSON/CSV/PDF/SQLite flows were verified via `FastAPI TestClient`.
- **Known limitations**: Live LLM screening requires `GROQ_API_KEY` in `.env`; scanned PDFs are flagged rather than OCR'd to keep dependencies lightweight.

## 10-Step Live-Demo Checklist (with Fallbacks)
1. Start server: `uvicorn app:app --port 8000` and open `http://127.0.0.1:8000`.
2. Verify pond ripples respond to pointer movement and clicks.
3. Click **Try demo (12 resumes)** (works 100% offline/without Groq quota).
4. Watch **How it decided** stream Pass 1/2 steps and scanned-PDF warning.
5. Expand **Ananya Sharma (95)** to show **Verified evidence (5/5)** quotes + interview questions.
6. Expand **Neha Kapoor (10)** to show **Injection flagged** & **Needs review** badges.
7. Expand **Ananya S. (74)** to show **Duplicate of Ananya Sharma** flag.
8. Toggle **Anonymised view** on and off to show bias-safe review.
9. Select 2 candidates -> click **Compare (2/2)**, then **Export CSV** / **Export PDF**.
10. Switch to **Job posting** tab -> click **Write job posting** -> show clarity score, rubric coverage, and India-aware platform blurbs.
