import asyncio
import csv
import io
import json
import os
from typing import List, Optional

from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response, StreamingResponse
from pydantic import BaseModel
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

import db
from demo_data import DEMO_CANDIDATES, DEMO_JD, DEMO_POSTING, DEMO_RESUMES, DEMO_RUBRIC
from llm import GROQ_FAST_MODEL, GROQ_STRONG_MODEL
from models import Rubric
from parsers import parse_upload
from pipeline import SCREENING_GRAPH, generate_posting, generate_rubric

load_dotenv()
app = FastAPI(title="Millpond HR Agent")


def ev(t: str, **k) -> str:
    return json.dumps({"type": t, **k}) + "\n"


class CandidateMetaUpdate(BaseModel):
    status: Optional[str] = None
    notes: Optional[str] = None


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "models": {"strong": GROQ_STRONG_MODEL, "fast": GROQ_FAST_MODEL},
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
    if not jd.strip():
        raise HTTPException(status_code=400, detail="Job description cannot be empty.")
    if not os.getenv("GROQ_API_KEY", "").strip() and jd.strip() == DEMO_JD.strip():
        return DEMO_POSTING
    return await generate_posting(jd, rubric or "")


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


@app.patch("/api/sessions/{session_id}/candidates/{file_name}")
def update_candidate(session_id: str, file_name: str, body: CandidateMetaUpdate):
    ok = db.update_candidate_meta(session_id, file_name, status=body.status, notes=body.notes)
    if not ok:
        raise HTTPException(status_code=404, detail="Candidate not found in session.")
    return {"ok": True}


@app.get("/api/sessions/{session_id}/export/csv")
def export_csv(session_id: str):
    sess = db.get_session(session_id)
    if not sess:
        raise HTTPException(status_code=404, detail="Session not found.")
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow([
        "Rank", "Name", "Email", "Score", "Verdict", "Recruiter Status",
        "Years Exp", "Location", "Notice Period", "Verified Evidence",
        "Needs Human Review", "Reasoning", "Red Flags", "Notes"
    ])
    for idx, c in enumerate(sess["candidates"], start=1):
        writer.writerow([
            idx,
            c.get("name", ""),
            c.get("email", ""),
            c.get("score", 0),
            c.get("verdict", ""),
            c.get("status", "unreviewed"),
            c.get("years_experience", 0),
            c.get("location", ""),
            c.get("notice_period", ""),
            f"{c.get('verified_evidence_count', 0)}/{c.get('total_criteria', 0)}",
            "Yes" if c.get("needs_human_review") else "No",
            c.get("reasoning", ""),
            "; ".join(c.get("red_flags", [])),
            c.get("notes", ""),
        ])
    return Response(
        content=buf.getvalue(),
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="millpond_{session_id}.csv"'},
    )


@app.get("/api/sessions/{session_id}/export/pdf")
def export_pdf(session_id: str):
    sess = db.get_session(session_id)
    if not sess:
        raise HTTPException(status_code=404, detail="Session not found.")
    buf = io.BytesIO()
    pdf = canvas.Canvas(buf, pagesize=letter)
    w, h = letter
    y = h - 48

    pdf.setFont("Helvetica-Bold", 16)
    pdf.drawString(44, y, f"Millpond Shortlist Summary: {sess['title'][:55]}")
    y -= 20
    pdf.setFont("Helvetica", 10)
    pdf.drawString(44, y, f"Session: {session_id}  |  Total screened: {len(sess['candidates'])}  |  Generated: {sess['created_at']}")
    y -= 22
    pdf.line(44, y, w - 44, y)
    y -= 20

    for idx, c in enumerate(sess["candidates"][:6], start=1):
        if y < 95:
            break
        pdf.setFont("Helvetica-Bold", 11)
        status = c.get("status", "unreviewed")
        pdf.drawString(
            44, y,
            f"#{idx}  {c.get('name', 'Candidate')}  —  {c.get('score', 0)}/100 ({c.get('verdict', '')}, {status})"
        )
        y -= 14
        pdf.setFont("Helvetica", 9.5)
        reason = (c.get("reasoning", "") or "")[:185]
        pdf.drawString(54, y, reason[:95])
        if len(reason) > 95:
            y -= 12
            pdf.drawString(54, y, reason[95:])
        y -= 13
        flags = "; ".join(c.get("red_flags", []))
        if flags:
            pdf.drawString(54, y, f"Worth asking: {flags[:90]}")
            y -= 13
        y -= 8

    pdf.save()
    return Response(
        content=buf.getvalue(),
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="millpond_{session_id}.pdf"'},
    )


@app.get("/")
def index():
    return FileResponse("index.html")
