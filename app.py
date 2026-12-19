import asyncio
import csv
import io
import json
import os
import textwrap
from typing import List, Literal, Optional

from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, Response, StreamingResponse
from pydantic import BaseModel
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

import db
from demo_data import DEMO_CANDIDATES, DEMO_JD, DEMO_POSTING, DEMO_RESUMES, DEMO_RUBRIC
from llm import GROQ_FAST_MODEL, GROQ_SECONDARY_MODEL, GROQ_STRONG_MODEL, cache_count
from models import Rubric
from parsers import MAX_ZIP_UNCOMPRESSED, parse_upload
from pipeline import SCREENING_GRAPH, generate_posting, generate_rubric

load_dotenv()
app = FastAPI(title="Millpond HR Agent")


def ev(t: str, **k) -> str:
    return json.dumps({"type": t, **k}) + "\n"


class CandidateMetaUpdate(BaseModel):
    status: Optional[Literal["unreviewed", "shortlisted", "starred", "rejected"]] = None
    notes: Optional[str] = None


def _csv_safe(val: object) -> str:
    """Neutralize spreadsheet formula injection (CWE-1236) in exported CSV cells."""
    s = str(val if val is not None else "")
    if s and s[0] in ("=", "+", "-", "@", "\t", "\r"):
        return "'" + s
    return s


def _pdf_safe(val: object) -> str:
    """Normalize common Unicode symbols so ReportLab built-in Helvetica renders cleanly."""
    s = str(val if val is not None else "")
    replacements = {
        "\u20b9": "INR ",
        "\u2014": "-",
        "\u2013": "-",
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2022": "*",
    }
    for src, dst in replacements.items():
        s = s.replace(src, dst)
    return s.encode("latin-1", errors="replace").decode("latin-1")


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "models": {
            "strong": GROQ_STRONG_MODEL,
            "fast": GROQ_FAST_MODEL,
            "secondary": GROQ_SECONDARY_MODEL,
        },
        "cache_entries": cache_count(),
        "has_groq_key": bool(os.getenv("GROQ_API_KEY", "").strip()),
        "has_gemini_key": bool(os.getenv("GEMINI_API_KEY", "").strip()),
    }


@app.post("/api/rubric")
async def build_rubric(jd: str = Form(...)):
    if not jd.strip():
        raise HTTPException(status_code=400, detail="Job description cannot be empty.")
    rubric = await generate_rubric(jd)
    return rubric.model_dump()


@app.post("/api/screen")
async def screen(
    jd: str = Form(...),
    resumes: List[UploadFile] = File(...),
    rubric: Optional[str] = Form(None),
):
    docs = []
    for idx, r in enumerate(resumes):
        raw = await r.read()
        if len(raw) > MAX_ZIP_UNCOMPRESSED:
            raise HTTPException(status_code=413, detail=f"File '{r.filename}' exceeds size limit.")
        docs.extend(parse_upload(r.filename or f"resume_{idx}.txt", raw))

    parsed_rubric: Optional[Rubric] = None
    if rubric and rubric.strip():
        try:
            parsed_rubric = Rubric.model_validate_json(rubric)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid rubric JSON: {exc}")

    async def run():
        queue: asyncio.Queue[Optional[str]] = asyncio.Queue()
        session_holder = {"id": None}

        async def emit(payload: dict):
            if payload.get("type") == "candidate" and session_holder["id"]:
                db.upsert_candidate(session_holder["id"], payload["candidate"])
            await queue.put(json.dumps(payload) + "\n")

        async def execute_graph():
            try:
                active_rubric = parsed_rubric
                if active_rubric is None:
                    await emit(
                        {
                            "type": "step",
                            "title": "Reading the job description",
                            "detail": "Turning the JD into a weighted rubric: must-haves, nice-to-haves, experience bar.",
                            "progress": 0.05,
                        }
                    )
                    active_rubric = await generate_rubric(jd)
                    await emit({"type": "rubric", "rubric": active_rubric.model_dump()})
                    await emit(
                        {
                            "type": "step",
                            "title": f"Rubric ready for {active_rubric.title}",
                            "detail": f"{len(active_rubric.criteria)} criteria, minimum {active_rubric.min_years:g} yrs.",
                            "progress": 0.08,
                        }
                    )
                else:
                    await emit(
                        {
                            "type": "step",
                            "title": f"Using your edited rubric for {active_rubric.title}",
                            "detail": f"{len(active_rubric.criteria)} weighted criteria, minimum {active_rubric.min_years:g} yrs.",
                            "progress": 0.08,
                        }
                    )

                sid = db.create_session(active_rubric.title, jd, active_rubric.model_dump())
                session_holder["id"] = sid
                await emit({"type": "session", "session_id": sid})

                await SCREENING_GRAPH.ainvoke(
                    {
                        "jd": jd,
                        "rubric": active_rubric,
                        "docs": docs,
                        "emit": emit,
                    }
                )
                await emit({"type": "done"})
            except Exception as exc:
                await emit(
                    {
                        "type": "step",
                        "title": "Screening interrupted",
                        "detail": str(exc)[:220],
                    }
                )
                await emit({"type": "done"})
            finally:
                await queue.put(None)

        task = asyncio.create_task(execute_graph())
        try:
            while True:
                try:
                    item = await asyncio.wait_for(queue.get(), timeout=5.0)
                except asyncio.TimeoutError:
                    yield ev("ping")
                    continue
                if item is None:
                    break
                yield item
        finally:
            if not task.done():
                task.cancel()

    return StreamingResponse(run(), media_type="application/x-ndjson")


@app.post("/api/posting")
async def posting(jd: str = Form(...), rubric: Optional[str] = Form(None)):
    norm_jd = jd.replace("\r\n", "\n").strip()
    if not norm_jd:
        raise HTTPException(status_code=400, detail="Job description cannot be empty.")
    if not os.getenv("GROQ_API_KEY", "").strip() and norm_jd == DEMO_JD.strip():
        return DEMO_POSTING
    return await generate_posting(norm_jd, rubric or "")


@app.post("/api/demo")
async def demo():
    sid = db.create_session(DEMO_RUBRIC["title"] + " (Demo)", DEMO_JD, DEMO_RUBRIC)

    async def run():
        yield ev("session", session_id=sid)
        yield ev("demo_init", jd=DEMO_JD, rubric=DEMO_RUBRIC, resume_count=len(DEMO_RESUMES))
        yield ev(
            "step",
            title="Demo mode: 12 synthetic resumes loaded",
            detail="Using precomputed cached results so the demo runs reliably even without Wi-Fi or API quota.",
            progress=0.08,
        )
        await asyncio.sleep(0.08)
        yield ev(
            "step",
            title="Scanned PDF detected: scanned_resume_scan.pdf",
            detail="No selectable text found (image-only PDF detected).",
            progress=0.12,
        )
        total = len(DEMO_CANDIDATES)
        for idx, cand in enumerate(DEMO_CANDIDATES, start=1):
            await asyncio.sleep(0.06)
            db.upsert_candidate(sid, cand)
            yield ev("candidate", candidate=cand)
            yield ev(
                "step",
                title=f"{cand['name']}: {cand['score']}/100 ({cand['verdict']})",
                detail=cand["reasoning"],
                progress=0.15 + 0.8 * (idx / total),
            )
        top3 = DEMO_CANDIDATES[:3]
        yield ev(
            "step",
            title="Shortlist ready",
            detail="Top picks: " + ", ".join(f"{c['name']} ({c['score']})" for c in top3),
            progress=1.0,
        )
        yield ev("done")

    return StreamingResponse(run(), media_type="application/x-ndjson")


@app.get("/api/sessions")
def get_sessions():
    return db.list_sessions()


@app.get("/api/sessions/{session_id}")
def get_session_detail(session_id: str):
    sess = db.get_session(session_id)
    if not sess:
        raise HTTPException(status_code=404, detail="Session not found.")
    return sess


@app.delete("/api/sessions/{session_id}")
def remove_session(session_id: str):
    if not db.delete_session(session_id):
        raise HTTPException(status_code=404, detail="Session not found.")
    return {"ok": True}


@app.patch("/api/sessions/{session_id}/candidates/{file_name:path}")
def update_candidate(session_id: str, file_name: str, body: CandidateMetaUpdate):
    ok = db.update_candidate_meta(session_id, file_name, status=body.status, notes=body.notes)
    if not ok:
        raise HTTPException(status_code=404, detail="Candidate not found in session.")
    return {"ok": True}


def _scrub_names(text: str, name_map: dict) -> str:
    """Replace any candidate names occurring inside reasoning/flags when exporting anonymised."""
    out = text or ""
    # Replace longest names first so 'Ananya Sharma' is replaced before 'Ananya'
    for orig in sorted(name_map.keys(), key=len, reverse=True):
        if len(orig) >= 3 and orig in out:
            out = out.replace(orig, name_map[orig])
    return out


@app.get("/api/sessions/{session_id}/export/csv")
def export_csv(session_id: str, anonymised: bool = Query(False)):
    sess = db.get_session(session_id)
    if not sess:
        raise HTTPException(status_code=404, detail="Session not found.")
    name_map = {
        c.get("name", ""): f"Candidate {idx:02d}"
        for idx, c in enumerate(sess["candidates"], start=1)
        if c.get("name")
    }
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow([
        "Rank", "Name", "Email", "Score", "Verdict", "Recruiter Status",
        "Years Exp", "Location", "Notice Period", "Verified Evidence",
        "Needs Human Review", "Reasoning", "Red Flags", "Notes"
    ])
    for idx, c in enumerate(sess["candidates"], start=1):
        name = f"Candidate {idx:02d}" if anonymised else c.get("name", "")
        email = "" if anonymised else c.get("email", "")
        loc = "" if anonymised else c.get("location", "")
        reasoning = _scrub_names(c.get("reasoning", ""), name_map) if anonymised else c.get("reasoning", "")
        flags = _scrub_names("; ".join(c.get("red_flags", [])), name_map) if anonymised else "; ".join(c.get("red_flags", []))
        notes = _scrub_names(c.get("notes", ""), name_map) if anonymised else c.get("notes", "")
        writer.writerow([
            idx,
            _csv_safe(name),
            _csv_safe(email),
            c.get("score", 0),
            _csv_safe(c.get("verdict", "")),
            _csv_safe(c.get("status", "unreviewed")),
            c.get("years_experience", 0),
            _csv_safe(loc),
            _csv_safe(c.get("notice_period", "")),
            f"{c.get('verified_evidence_count', 0)}/{c.get('total_criteria', 0)}",
            "Yes" if c.get("needs_human_review") else "No",
            _csv_safe(reasoning),
            _csv_safe(flags),
            _csv_safe(notes),
        ])
    suffix = "_anon" if anonymised else ""
    return Response(
        content=buf.getvalue(),
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="millpond_{session_id}{suffix}.csv"'},
    )


@app.get("/api/sessions/{session_id}/export/pdf")
def export_pdf(session_id: str, anonymised: bool = Query(False)):
    sess = db.get_session(session_id)
    if not sess:
        raise HTTPException(status_code=404, detail="Session not found.")
    name_map = {
        c.get("name", ""): f"Candidate {idx:02d}"
        for idx, c in enumerate(sess["candidates"], start=1)
        if c.get("name")
    }
    buf = io.BytesIO()
    pdf = canvas.Canvas(buf, pagesize=letter)
    w, h = letter
    y = h - 48

    def draw_header():
        nonlocal y
        y = h - 48
        pdf.setFont("Helvetica-Bold", 15)
        title_txt = _pdf_safe(f"Millpond Shortlist Summary: {sess['title'][:58]}")
        pdf.drawString(44, y, title_txt)
        y -= 18
        pdf.setFont("Helvetica", 9.5)
        mode_lbl = "Anonymised" if anonymised else "Standard"
        pdf.drawString(
            44, y,
            _pdf_safe(f"Session: {session_id}  |  View: {mode_lbl}  |  Total: {len(sess['candidates'])}  |  {sess['created_at']}"),
        )
        y -= 14
        pdf.line(44, y, w - 44, y)
        y -= 18

    draw_header()
    for idx, c in enumerate(sess["candidates"], start=1):
        if y < 90:
            pdf.showPage()
            draw_header()
        disp_name = f"Candidate {idx:02d}" if anonymised else c.get("name", "Candidate")
        status = c.get("status", "unreviewed")
        pdf.setFont("Helvetica-Bold", 10.5)
        pdf.drawString(
            44, y,
            _pdf_safe(f"#{idx}  {disp_name}  -  {c.get('score', 0)}/100 ({c.get('verdict', '')}, {status})"),
        )
        y -= 13
        pdf.setFont("Helvetica", 9)
        reasoning = _scrub_names(c.get("reasoning", ""), name_map) if anonymised else c.get("reasoning", "")
        for line in textwrap.wrap(_pdf_safe(reasoning), width=96)[:3]:
            pdf.drawString(54, y, line)
            y -= 11.5
        flags_raw = "; ".join(c.get("red_flags", []))
        flags = _scrub_names(flags_raw, name_map) if anonymised else flags_raw
        if flags:
            for line in textwrap.wrap(_pdf_safe(f"Worth asking: {flags}"), width=96)[:2]:
                pdf.drawString(54, y, line)
                y -= 11.5
        y -= 8

    pdf.save()
    suffix = "_anon" if anonymised else ""
    return Response(
        content=buf.getvalue(),
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="millpond_{session_id}{suffix}.pdf"'},
    )


@app.get("/")
def index():
    return FileResponse("index.html")
