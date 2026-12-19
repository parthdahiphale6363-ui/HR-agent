import asyncio
import hashlib
import json
import logging
import os
import random
import re
import sqlite3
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
GEMINI_FALLBACK_MODEL = os.getenv("GEMINI_FALLBACK_MODEL", "gemini-2.0-flash")

# Max 2 concurrent LLM calls to stay under free-tier rate limits
LLM_SEMAPHORE = asyncio.Semaphore(2)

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


def build_structured_chain(
    prompt: ChatPromptTemplate,
    schema: Type[BaseModel],
    prefer: str = "strong",
    temperature: float = 0.0,
):
    """
    Build a structured-output chain where .with_structured_output(schema)
    is applied to EACH model BEFORE .with_fallbacks(), ensuring every
    fallback returns valid Pydantic schema output.
    """
    strong_structured = _make_groq(GROQ_STRONG_MODEL, temperature).with_structured_output(schema)
    fast_structured = _make_groq(GROQ_FAST_MODEL, temperature).with_structured_output(schema)
    fallbacks = []
    if prefer == "fast":
        primary = fast_structured
        fallbacks.append(strong_structured)
    else:
        primary = strong_structured
        fallbacks.append(fast_structured)

    if GROQ_SECONDARY_MODEL and GROQ_SECONDARY_MODEL not in (GROQ_STRONG_MODEL, GROQ_FAST_MODEL):
        fallbacks.append(_make_groq(GROQ_SECONDARY_MODEL, temperature).with_structured_output(schema))

    gemini_raw = _make_gemini(temperature)
    if gemini_raw is not None:
        fallbacks.append(gemini_raw.with_structured_output(schema))

    return prompt | primary.with_fallbacks(fallbacks)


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
) -> BaseModel:
    """
    Invoke a structured chain under the global concurrency semaphore with
    Retry-After / exponential backoff on 429s and a retry on malformed output.
    """
    last_exc: Optional[Exception] = None
    for attempt in range(max_attempts):
        try:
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
