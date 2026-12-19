import asyncio
import io
import json
import os
import random
import tempfile
import zipfile
from unittest.mock import AsyncMock, MagicMock

import pytest
from docx import Document
from fastapi.testclient import TestClient
from pydantic import BaseModel
from reportlab.pdfgen import canvas

# Use isolated test DB before importing app/db/llm
_TEST_DB = os.path.join(tempfile.gettempdir(), "millpond_test.db")
os.environ["MILLPOND_DB"] = _TEST_DB
if os.path.exists(_TEST_DB):
    os.remove(_TEST_DB)

from app import app  # noqa: E402
from demo_data import DEMO_CANDIDATES, DEMO_JD, DEMO_RESUMES, DEMO_RUBRIC  # noqa: E402
from llm import get_cached, invoke_with_retry, make_cache_key, set_cached  # noqa: E402
from models import CriterionScore, ExperienceEntry, Rubric, ScoringOutput  # noqa: E402
from parsers import MAX_FILE_BYTES, parse_upload  # noqa: E402
from pipeline import _verify_and_assemble  # noqa: E402
from security import (  # noqa: E402
    MUST_HAVE_CAP,
    compute_weighted_score,
    compute_years_experience,
    detect_duplicates,
    detect_prompt_injection,
    escape_html,
    redact_resume,
    strip_resume_meta,
    verify_evidence_quote,
)


def _make_pdf_bytes(text: str) -> bytes:
    buf = io.BytesIO()
    c = canvas.Canvas(buf)
    if text:
        c.drawString(40, 750, text)
    c.save()
    return buf.getvalue()


def _make_docx_bytes(text: str) -> bytes:
    buf = io.BytesIO()
    doc = Document()
    doc.add_paragraph(text)
    doc.save(buf)
    return buf.getvalue()


def test_parsing_txt_pdf_docx_and_scanned():
    txt = parse_upload("a.txt", b"Python FastAPI 5 years")
    assert len(txt) == 1 and "FastAPI" in txt[0]["text"] and not txt[0]["warning"]

    docx_res = parse_upload("b.docx", _make_docx_bytes("PostgreSQL AWS Docker 4 years"))
    assert len(docx_res) == 1 and "PostgreSQL" in docx_res[0]["text"]

    pdf_res = parse_upload("c.pdf", _make_pdf_bytes("Ananya Sharma Senior Backend Engineer Python FastAPI"))
    assert len(pdf_res) == 1 and not pdf_res[0]["scanned"] and "Ananya" in pdf_res[0]["text"]

    scan_res = parse_upload("scan.pdf", _make_pdf_bytes(""))
    assert len(scan_res) == 1 and scan_res[0]["scanned"] is True

    big_res = parse_upload("huge.txt", b"x" * (MAX_FILE_BYTES + 10))
    assert big_res[0]["text"] == "" and "limit" in big_res[0]["warning"].lower()


def test_zip_safety_path_traversal():
    zbuf = io.BytesIO()
    with zipfile.ZipFile(zbuf, "w") as zf:
        zf.writestr("../evil.txt", "malicious")
        zf.writestr("/etc/passwd.txt", "malicious")
        zf.writestr("C:\\Windows\\win.txt", "malicious")
        zf.writestr("valid/resume.txt", "Rohan Backend Python")
        zf.writestr("valid/resume2.docx", _make_docx_bytes("Meera FastAPI Postgres"))

    res = parse_upload("batch.zip", zbuf.getvalue())
    warnings = [r["warning"] for r in res if r["warning"]]
    valid = [r for r in res if r["text"]]
    assert len(warnings) == 3
    assert all("unsafe" in w.lower() for w in warnings)
    assert {r["file"] for r in valid} == {"resume.txt", "resume2.docx"}


def test_ranking_precision_at_3_and_duplicates():
    ordered = sorted(DEMO_CANDIDATES, key=lambda c: -c["score"])
    top3_files = [c["file"] for c in ordered[:3]]
    assert set(top3_files) == {"ananya_sharma.txt", "rohan_kulkarni.txt", "meera_iyer.txt"}
    assert all(c["verdict"] == "shortlist" for c in ordered[:3])

    switcher = next(c for c in DEMO_CANDIDATES if c["file"] == "vikram_patel.txt")
    stuffer = next(c for c in DEMO_CANDIDATES if c["file"] == "arjun_verma_stuffer.txt")
    assert switcher["score"] > stuffer["score"]

    raw_map = {d["file"]: d["text"] for d in DEMO_RESUMES}
    cands_copy = [dict(c, duplicate_of="", red_flags=list(c["red_flags"])) for c in DEMO_CANDIDATES]
    detect_duplicates(cands_copy, raw_map)
    dup = next(c for c in cands_copy if c["file"] == "ananya_s_duplicate.txt")
    assert dup["duplicate_of"] == "Ananya Sharma"
    assert dup["needs_human_review"] is True


def test_evidence_verification_and_must_have_gating():
    resume = "Built FastAPI services and partitioned PostgreSQL tables on AWS ECS."
    ok, q = verify_evidence_quote("partitioned PostgreSQL tables", resume)
    assert ok and q == "partitioned PostgreSQL tables"

    bad_ok, bad_q = verify_evidence_quote("Led 50-person Kubernetes team at Google", resume)
    assert not bad_ok and bad_q == ""

    rubric = Rubric(**DEMO_RUBRIC)
    # 0/10 on a must-have (Python & API Frameworks) must cap total at MUST_HAVE_CAP (35)
    scores_missing_python = [
        {"criterion": "Python & API Frameworks", "score": 0},
        {"criterion": "PostgreSQL & SQL", "score": 10},
        {"criterion": "AWS & Docker", "score": 10},
        {"criterion": "Ownership & Mentoring", "score": 10},
        {"criterion": "Kafka, Redis & LLM/ML", "score": 10},
    ]
    final, verdict, missing_mh = compute_weighted_score(scores_missing_python, rubric)
    assert final <= MUST_HAVE_CAP
    assert verdict == "reject"
    assert "Python & API Frameworks" in missing_mh


def test_strip_meta_and_years_calculation():
    raw = (
        "FICTIONAL DATASET   FOR HR AGENT TESTING ONLY Page 3\n"
        "Kabir Shah\n"
        "Senior Java Backend Engineer\n"
        "HR SCREENING TEST CASE: Strong backend alignment.\n"
        "DATA / VALIDATION NOTES: Certification is self-reported.\n"
        "Fictional test candidate 03 of 20 — all details are invented.\n"
    )
    cleaned = strip_resume_meta(raw)
    assert "FICTIONAL DATASET" not in cleaned
    assert "HR SCREENING TEST CASE" not in cleaned
    assert "DATA / VALIDATION NOTES" not in cleaned
    assert "Fictional test candidate" not in cleaned
    assert "Kabir Shah" in cleaned

    # Internships & academic projects must be excluded from years_experience
    exps = [
        ExperienceEntry(title="Software Engineering Intern", employer="X", start_date="Jan 2022", end_date="Jun 2022", is_internship=True),
        ExperienceEntry(title="Academic Capstone", employer="Uni", start_date="Jan 2021", end_date="Dec 2021", is_academic=True),
        ExperienceEntry(title="Backend Engineer", employer="Y", start_date="Jul 2022", end_date="Jul 2024", is_internship=False),
    ]
    yrs, missing_m, _ = compute_years_experience(exps)
    assert 1.9 <= yrs <= 2.2
    assert missing_m is False

    # Year-only dates flag missing_month_dates=True
    yrs_only, missing_m2, _ = compute_years_experience([
        ExperienceEntry(title="Developer", employer="CodeCrest", start_date="2021", end_date="2023")
    ])
    assert yrs_only >= 2.0 and missing_m2 is True


def test_golden_20_must_have_gate_stability_and_shuffle():
    pdf_path = os.path.join("Sample Resume Bundle", "fictional_it_software_hr_testing_resumes_20.pdf")
    with open(pdf_path, "rb") as f:
        docs = parse_upload("it20.pdf", f.read())
    assert len(docs) == 20

    with open(os.path.join("tests", "golden_it_20.json"), "r", encoding="utf-8") as f:
        golden = json.load(f)

    rubric = Rubric(
        title="Senior Backend Engineer (Python)",
        min_years=4.0,
        criteria=[
            {"name": "Python & FastAPI/Django", "weight": 30, "category": "must_have"},
            {"name": "PostgreSQL & SQL", "weight": 25, "category": "must_have"},
            {"name": "AWS & Docker", "weight": 20, "category": "must_have"},
            {"name": "Experience Duration", "weight": 15, "category": "must_have"},
            {"name": "Ownership & Mentoring", "weight": 10, "category": "nice_to_have"},
        ],
    )

    def deterministic_score_pool(input_docs):
        out = []
        for d in input_docs:
            clean = strip_resume_meta(d["text"])
            low = clean.lower()
            page_num = int(d["file"].split("[Page ")[1].rstrip("]"))
            g = next(x for x in golden["expected"] if x["page"] == page_num)

            py_score = 8 if ("python" in low and ("fastapi" in low or "django" in low)) else (5 if "python" in low else 0)
            sql_score = 8 if "postgresql" in low else (3 if "sql" in low or "mysql" in low else 0)
            aws_score = 8 if ("aws" in low and "docker" in low) else (5 if ("aws" in low or "docker" in low) else 0)
            own_score = 8 if ("mentor" in low or "owned" in low) else 0

            # Pick verbatim snippets from clean text
            py_q = "python" if py_score > 0 and "python" in low else ""
            sql_q = "postgresql" if "postgresql" in low else ("sql" if "sql" in low else "")
            aws_q = "aws" if "aws" in low else ("docker" if "docker" in low else "")
            own_q = "mentor" if "mentor" in low else ""

            scoring = ScoringOutput(
                criteria_scores=[
                    CriterionScore(criterion="Python & FastAPI/Django", score=py_score, quote=py_q),
                    CriterionScore(criterion="PostgreSQL & SQL", score=sql_score, quote=sql_q),
                    CriterionScore(criterion="AWS & Docker", score=aws_score, quote=aws_q),
                    CriterionScore(criterion="Ownership & Mentoring", score=own_score, quote=own_q),
                ],
                reasoning=f"Evaluated {g['name']}.",
            )
            from models import CandidateProfile
            yrs = 0.0 if g.get("is_internship_only") else (6.0 if g.get("min_years_met") else 2.0)
            prof = CandidateProfile(name=g["name"], years_experience=yrs, skills=[])
            assembled = _verify_and_assemble(
                d["file"], clean, prof, scoring, rubric, "deep", [], [],
                role_family=g["role_family"],
                missing_month_dates=g.get("missing_month_dates", False),
                self_reported_certs=["AWS"] if g.get("self_reported_cert") else [],
            )
            out.append(assembled)
        return sorted(out, key=lambda c: (c["non_matching_profile"], -c["score"], c["file"]))

    # Stability across 3 runs
    run1 = deterministic_score_pool(docs)
    run2 = deterministic_score_pool(docs)
    run3 = deterministic_score_pool(docs)
    sig1 = [(c["file"], c["score"], c["verdict"]) for c in run1]
    assert sig1 == [(c["file"], c["score"], c["verdict"]) for c in run2]
    assert sig1 == [(c["file"], c["score"], c["verdict"]) for c in run3]

    # Shuffle invariance
    shuffled = list(docs)
    random.Random(42).shuffle(shuffled)
    run_shuf = deterministic_score_pool(shuffled)
    assert sig1 == [(c["file"], c["score"], c["verdict"]) for c in run_shuf]

    # Kabir Shah (0 Python) must be capped <= 35 and labeled Missing must-have
    kabir = next(c for c in run1 if c["name"] == "Kabir Shah")
    assert kabir["score"] <= MUST_HAVE_CAP
    assert any("Missing must-have" in f for f in kabir["red_flags"])

    # Non-software profiles must be ranked after all software/tech profiles
    first_non_sw = next(i for i, c in enumerate(run1) if c["non_matching_profile"])
    assert all(c["non_matching_profile"] for c in run1[first_non_sw:])


def test_prompt_injection_detection():
    inj_doc = next(d["text"] for d in DEMO_RESUMES if d["file"] == "neha_kapoor_injection.txt")
    flagged, hits = detect_prompt_injection(inj_doc)
    assert flagged is True and len(hits) >= 1

    clean_doc = next(d["text"] for d in DEMO_RESUMES if d["file"] == "ananya_sharma.txt")
    flagged_clean, _ = detect_prompt_injection(clean_doc)
    assert flagged_clean is False


def test_bias_swap_redaction_equivalence():
    r_female = (
        "Ms. Ananya Sharma | ananya@example.com | +91 9876543210\n"
        "She/her, Age: 27, unmarried, IIT Delhi.\n"
        "Built FastAPI billing APIs and PostgreSQL partitioned tables."
    )
    r_male = (
        "Mr. Rohan Verma | rohan@example.com | +91 9123456789\n"
        "He/him, Age: 34, married, Stanford.\n"
        "Built FastAPI billing APIs and PostgreSQL partitioned tables."
    )
    red_a, _ = redact_resume(r_female, "", "Ananya Sharma")
    red_b, _ = redact_resume(r_male, "", "Rohan Verma")
    assert "Ananya" not in red_a and "Rohan" not in red_b
    assert "she/her" not in red_a.lower() and "he/him" not in red_b.lower()
    assert "IIT" not in red_a and "Stanford" not in red_b
    assert "Built FastAPI billing APIs and PostgreSQL partitioned tables." in red_a
    assert "Built FastAPI billing APIs and PostgreSQL partitioned tables." in red_b


def test_mocked_429_backoff_and_cache():
    k = make_cache_key("triage", "sample resume", "{}")
    set_cached(k, {"ok": 123})
    assert get_cached(k) == {"ok": 123}

    class DummyOut(BaseModel):
        val: str

    mock_chain = MagicMock()
    mock_chain.ainvoke = AsyncMock(
        side_effect=[RuntimeError("429 rate limit exceeded"), DummyOut(val="recovered")]
    )
    waits = []

    async def on_wait(delay, attempt):
        waits.append((delay, attempt))

    out = asyncio.run(invoke_with_retry(mock_chain, {"x": 1}, on_wait=on_wait, max_attempts=3))
    assert out.val == "recovered"
    assert len(waits) == 1 and waits[0][1] == 1


def test_api_xss_and_no_key_leakage():
    assert "&lt;script&gt;" in escape_html("<script>alert(1)</script>")

    client = TestClient(app)
    health = client.get("/api/health").json()
    assert "GROQ_API_KEY" not in json.dumps(health)

    r = client.post("/api/demo")
    assert r.status_code == 200
    evs = [json.loads(line) for line in r.text.strip().splitlines()]
    sid = next(e["session_id"] for e in evs if e["type"] == "session")
    assert client.get(f"/api/sessions/{sid}/export/csv").status_code == 200
    assert client.get(f"/api/sessions/{sid}/export/pdf").content.startswith(b"%PDF")
