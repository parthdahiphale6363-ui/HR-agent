import asyncio
import io
import json
import os
from typing import List, Optional

from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from pypdf import PdfReader

from llm import GROQ_FAST_MODEL, GROQ_STRONG_MODEL
from models import Rubric
from pipeline import SCREENING_GRAPH, generate_posting, generate_rubric
from demo_data import DEMO_CANDIDATES, DEMO_JD, DEMO_RESUMES, DEMO_RUBRIC

load_dotenv()
app = FastAPI(title="Millpond HR Agent")


def read_resume_bytes(name: str, data: bytes) -> str:
    if name.lower().endswith(".pdf"):
        try:
            reader = PdfReader(io.BytesIO(data))
            return "\n".join((p.extract_text() or "") for p in reader.pages)
        except Exception:
            return ""
    return data.decode("utf-8", errors="ignore")


def ev(t: str, **k) -> str:
    return json.dumps({"type": t, **k}) + "\n"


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
    docs = [
        {"file": r.filename or f"resume_{idx}.txt", "text": read_resume_bytes(r.filename or "", await r.read())}
        for idx, r in enumerate(resumes)
    ]

    parsed_rubric: Optional[Rubric] = None
    if rubric and rubric.strip():
        try:
            parsed_rubric = Rubric.model_validate_json(rubric)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid rubric JSON: {exc}")

    async def run():
        queue: asyncio.Queue[Optional[str]] = asyncio.Queue()

        async def emit(payload: dict):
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
                item = await queue.get()
                if item is None:
                    break
                yield item
        finally:
            if not task.done():
                task.cancel()

    return StreamingResponse(run(), media_type="application/x-ndjson")


@app.post("/api/posting")
async def posting(jd: str = Form(...)):
    if not jd.strip():
        raise HTTPException(status_code=400, detail="Job description cannot be empty.")
    return (await generate_posting(jd)).model_dump()


@app.post("/api/demo")
async def demo():
    async def run():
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
            title="Skipped scanned PDF: scanned_resume_scan.pdf",
            detail="No selectable text found (image-only PDF detected).",
            progress=0.12,
        )
        total = len(DEMO_CANDIDATES)
        for idx, cand in enumerate(DEMO_CANDIDATES, start=1):
            await asyncio.sleep(0.07)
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


@app.get("/")
def index():
    return FileResponse("index.html")
