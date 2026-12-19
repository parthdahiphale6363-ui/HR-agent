import asyncio
import hashlib
import json
import logging
import os
import random
import re
import sqlite3
import time
from collections import defaultdict, deque
from typing import Any, Awaitable, Callable, Optional, Type

logger = logging.getLogger("millpond")
if not logger.handlers:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from pydantic import BaseModel

load_dotenv()

GROQ_STRONG_MODEL = os.getenv("GROQ_STRONG_MODEL", os.getenv("SMART_MODEL", "openai/gpt-oss-120b"))
GROQ_FAST_MODEL = os.getenv("GROQ_FAST_MODEL", os.getenv("SCORE_MODEL", "openai/gpt-oss-20b"))
GROQ_SECONDARY_MODEL = os.getenv("GROQ_SECONDARY_MODEL", "qwen/qwen3.8-27b")
GEMINI_FALLBACK_MODEL = os.getenv("GEMINI_FALLBACK_MODEL", "gemini-3.1-flash-lite")

# Max 2 concurrent LLM calls to stay under free-tier rate limits
LLM_SEMAPHORE = asyncio.Semaphore(2)

# Lightweight per-model sliding-window token pacer (Groq free tier ~8,000 TPM per model)
_MODEL_USAGE: dict[str, deque[tuple[float, int]]] = defaultdict(deque)
_MODEL_LOCK = asyncio.Lock()
_GROQ_TPM_SOFT_CAP = int(os.getenv("GROQ_TPM_SOFT_CAP", "6800"))

CACHE_DB_PATH = os.getenv("MILLPOND_DB", "millpond.db")


def _connect() -> sqlite3.Connection:
    parent = os.path.dirname(CACHE_DB_PATH)
    if parent:
        os.makedirs(parent, exist_ok=True)
    conn = sqlite3.connect(CACHE_DB_PATH, timeout=10.0)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA busy_timeout=10000")
    return conn


def _init_cache_table() -> None:
    with _connect() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS llm_cache (
                cache_key TEXT PRIMARY KEY,
                payload_json TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            """
        )


_init_cache_table()


def cache_count() -> int:
    try:
        with _connect() as conn:
            row = conn.execute("SELECT COUNT(*) FROM llm_cache").fetchone()
            return int(row[0]) if row else 0
    except Exception:
        return 0


def make_cache_key(kind: str, resume_text: str, rubric_json: str) -> str:
    h = hashlib.sha256()
    h.update(kind.encode("utf-8"))
    h.update(b":")
    h.update(rubric_json.encode("utf-8"))
    h.update(b":")
    h.update(resume_text.encode("utf-8"))
    return h.hexdigest()


def get_cached(cache_key: str) -> Optional[dict]:
    try:
        with _connect() as conn:
            row = conn.execute(
                "SELECT payload_json FROM llm_cache WHERE cache_key = ?", (cache_key,)
            ).fetchone()
            if row:
                return json.loads(row[0])
    except Exception:
        return None
    return None


def set_cached(cache_key: str, data: dict) -> None:
    try:
        with _connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO llm_cache (cache_key, payload_json) VALUES (?, ?)",
                (cache_key, json.dumps(data)),
            )
    except Exception:
        pass


def truncate_for_tokens(text: str, max_chars: int = 9000) -> str:
    """Token-aware truncation preserving head (summary/recent) and tail (skills/education)."""
    text = (text or "").strip()
    if len(text) <= max_chars:
        return text
    head = int(max_chars * 0.7)
    tail = max_chars - head - 40
    return text[:head] + "\n\n...[truncated for length]...\n\n" + text[-tail:]


def _make_groq(model_name: str, temperature: float = 0.0) -> ChatGroq:
    return ChatGroq(
        model=model_name,
        temperature=temperature,
        max_retries=0,  # Our invoke_with_retry handles 429s immediately and emits UI status
        timeout=20.0,
    )


def _make_gemini(temperature: float = 0.0) -> Optional[Any]:
    gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not gemini_key:
        return None
    try:
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(
            model=GEMINI_FALLBACK_MODEL,
            google_api_key=gemini_key,
            temperature=temperature,
            timeout=20.0,
        )
    except Exception:
        return None


async def _pace_model(model_name: str, est_tokens: int = 1400) -> None:
    """Proactively pace requests per model to avoid bursting past Groq's 8k TPM cap."""
    if not model_name or "gemini" in model_name.lower():
        return
    async with _MODEL_LOCK:
        now = time.monotonic()
        q = _MODEL_USAGE[model_name]
        while q and now - q[0][0] > 60.0:
            q.popleft()
        used = sum(tok for _, tok in q)
        if used + est_tokens > _GROQ_TPM_SOFT_CAP and q:
            wait_s = max(0.5, min(12.0, 60.5 - (now - q[0][0])))
            await asyncio.sleep(wait_s)
            now = time.monotonic()
            while q and now - q[0][0] > 60.0:
                q.popleft()
        q.append((time.monotonic(), est_tokens))


def build_structured_chain(
    prompt: ChatPromptTemplate,
    schema: Type[BaseModel],
    prefer: str = "strong",
    temperature: float = 0.0,
    rotation_idx: int = 0,
):
    """
    Build a structured-output chain where .with_structured_output(schema)
    is applied to EACH model BEFORE .with_fallbacks(), ensuring every
    fallback returns valid Pydantic schema output.
    """
    strong_structured = _make_groq(GROQ_STRONG_MODEL, temperature).with_structured_output(schema)
    fast_structured = _make_groq(GROQ_FAST_MODEL, temperature).with_structured_output(schema)
    sec_structured = (
        _make_groq(GROQ_SECONDARY_MODEL, temperature).with_structured_output(schema)
        if GROQ_SECONDARY_MODEL and GROQ_SECONDARY_MODEL not in (GROQ_STRONG_MODEL, GROQ_FAST_MODEL)
        else None
    )
    gemini_raw = _make_gemini(temperature)
    gemini_structured = gemini_raw.with_structured_output(schema) if gemini_raw is not None else None

    if prefer == "fast":
        pool = [fast_structured]
        if sec_structured is not None:
            pool.append(sec_structured)
        pool.append(strong_structured)
        if gemini_structured is not None:
            pool.append(gemini_structured)
        # Rotate across fast/secondary models so consecutive chunks hit separate TPM buckets
        rot = rotation_idx % (2 if sec_structured is not None else 1)
        primary = pool[rot]
        fallbacks = [m for i, m in enumerate(pool) if i != rot]
        chain = prompt | primary.with_fallbacks(fallbacks)
        chain._millpond_primary = GROQ_SECONDARY_MODEL if (rot == 1 and sec_structured is not None) else GROQ_FAST_MODEL
        return chain

    primary = strong_structured
    fallbacks = [fast_structured]
    if sec_structured is not None:
        fallbacks.append(sec_structured)
    if gemini_structured is not None:
        fallbacks.append(gemini_structured)
    chain = prompt | primary.with_fallbacks(fallbacks)
    chain._millpond_primary = GROQ_STRONG_MODEL
    return chain


def _is_rate_limit_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return "429" in msg or "rate limit" in msg or "rate_limit" in msg or "quota" in msg or "too many requests" in msg


def _parse_retry_seconds(exc: Exception) -> Optional[int]:
    m = re.search(r"try again in\s+(\d+(?:\.\d+)?)\s*s", str(exc), flags=re.IGNORECASE)
    if m:
        return max(2, min(35, int(float(m.group(1)) + 1.5)))
    return None


async def invoke_with_retry(
    chain: Any,
    payload: dict,
    on_wait: Optional[Callable[[int, int], Awaitable[None]]] = None,
    max_attempts: int = 6,
    est_tokens: int = 1400,
) -> BaseModel:
    """
    Invoke a structured chain under the global concurrency semaphore with
    proactive per-model token pacing, Retry-After / exponential backoff on 429s,
    and a retry on malformed output.
    """
    last_exc: Optional[Exception] = None
    primary_model = getattr(chain, "_millpond_primary", GROQ_FAST_MODEL)
    for attempt in range(max_attempts):
        try:
            await _pace_model(primary_model, est_tokens=est_tokens)
            async with LLM_SEMAPHORE:
                return await chain.ainvoke(payload)
        except Exception as exc:
            last_exc = exc
            if _is_rate_limit_error(exc) and attempt < max_attempts - 1:
                parsed = _parse_retry_seconds(exc)
                delay = parsed if parsed is not None else min(30, int(3 * (2 ** attempt) + random.uniform(0.5, 1.5)))
                if on_wait is not None:
                    await on_wait(delay, attempt + 1)
                await asyncio.sleep(delay)
                continue
            if attempt < min(2, max_attempts - 1):
                await asyncio.sleep(0.6)
                continue
            raise
    assert last_exc is not None
    raise last_exc
