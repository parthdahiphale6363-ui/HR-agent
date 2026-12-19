import asyncio
import io
import json
import os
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
from models import CandidateProfile, Rubric, ScoringOutput  # noqa: E402
from parsers import MAX_FILE_BYTES, parse_upload  # noqa: E402
from security import (  # noqa: E402
    compute_weighted_score,
    detect_duplicates,
    detect_prompt_injection,
    escape_html,
    redact_resume,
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
    # TXT
    txt = parse_upload("a.txt", b"Python FastAPI 5 years")
    assert len(txt) == 1 and "FastAPI" in txt[0]["text"] and not txt[0]["warning"]

    # DOCX
    docx_res = parse_upload("b.docx", _make_docx_bytes("PostgreSQL AWS Docker 4 years"))
    assert len(docx_res) == 1 and "PostgreSQL" in docx_res[0]["text"]

    # Valid PDF
    pdf_res = parse_upload("c.pdf", _make_pdf_bytes("Ananya Sharma Senior Backend Engineer Python FastAPI"))
    assert len(pdf_res) == 1 and not pdf_res[0]["scanned"] and "Ananya" in pdf_res[0]["text"]

    # Scanned/empty PDF
    scan_res = parse_upload("scan.pdf", _make_pdf_bytes(""))
    assert len(scan_res) == 1 and scan_res[0]["scanned"] is True

    # Oversized file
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
    # Verify demo/golden ranking properties
    ordered = sorted(DEMO_CANDIDATES, key=lambda c: -c["score"])
    top3_files = [c["file"] for c in ordered[:3]]
    assert set(top3_files) == {"ananya_sharma.txt", "rohan_kulkarni.txt", "meera_iyer.txt"}
    # Precision@3 == 1.0 (all top 3 are strong)
    assert all(c["verdict"] == "strong" for c in ordered[:3])

    # Career switcher > keyword stuffer
    switcher = next(c for c in DEMO_CANDIDATES if c["file"] == "vikram_patel.txt")
    stuffer = next(c for c in DEMO_CANDIDATES if c["file"] == "arjun_verma_stuffer.txt")
    assert switcher["score"] > stuffer["score"]

    # Duplicate detection flags Ananya S.
    raw_map = {d["file"]: d["text"] for d in DEMO_RESUMES}
    cands_copy = [dict(c, duplicate_of="", red_flags=list(c["red_flags"])) for c in DEMO_CANDIDATES]
    detect_duplicates(cands_copy, raw_map)
    dup = next(c for c in cands_copy if c["file"] == "ananya_s_duplicate.txt")
    assert dup["duplicate_of"] == "Ananya Sharma"
    assert dup["needs_human_review"] is True


def test_evidence_verification_and_weighted_math():
    resume = "Built FastAPI services and partitioned PostgreSQL tables on AWS ECS."
    ok, q = verify_evidence_quote("partitioned PostgreSQL tables", resume)
    assert ok and q == "partitioned PostgreSQL tables"

    bad_ok, bad_q = verify_evidence_quote("Led 50-person Kubernetes team at Google", resume)
    assert not bad_ok and bad_q == ""

    rubric = Rubric(**DEMO_RUBRIC)
    scores = [
        {"criterion": "Python & API Frameworks", "score": 10},
        {"criterion": "PostgreSQL & SQL", "score": 10},
        {"criterion": "AWS & Docker", "score": 10},
        {"criterion": "Ownership & Mentoring", "score": 0},
        {"criterion": "Kafka, Redis & LLM/ML", "score": 0},
    ]
    final, verdict = compute_weighted_score(scores, rubric)
    # (9+8+7) / (9+8+7+6+4) = 24/34 = 70.58 -> 71 -> maybe
    assert final == 71 and verdict == "maybe"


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
    # Both redact to the exact same signal-preserving text (except [UNIVERSITY] vs [UNIVERSITY] Delhi)
    assert "Ananya" not in red_a and "Rohan" not in red_b
    assert "she/her" not in red_a.lower() and "he/him" not in red_b.lower()
    assert "IIT" not in red_a and "Stanford" not in red_b
    assert "Built FastAPI billing APIs and PostgreSQL partitioned tables." in red_a
    assert "Built FastAPI billing APIs and PostgreSQL partitioned tables." in red_b


def test_mocked_429_backoff_and_cache():
    # Cache round-trip
    k = make_cache_key("triage", "sample resume", "{}")
    set_cached(k, {"ok": 123})
    assert get_cached(k) == {"ok": 123}

    # Mocked 429 backoff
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

    # Demo + CSV/PDF export round-trip
    r = client.post("/api/demo")
    assert r.status_code == 200
    evs = [json.loads(line) for line in r.text.strip().splitlines()]
    sid = next(e["session_id"] for e in evs if e["type"] == "session")
    assert client.get(f"/api/sessions/{sid}/export/csv").status_code == 200
    assert client.get(f"/api/sessions/{sid}/export/pdf").content.startswith(b"%PDF")
