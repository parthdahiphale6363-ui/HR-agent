import json
import os
import sqlite3
import uuid
from typing import Any, Dict, List, Optional

DB_PATH = os.getenv("MILLPOND_DB", "millpond.db")


def _connect() -> sqlite3.Connection:
    parent = os.path.dirname(DB_PATH)
    if parent:
        os.makedirs(parent, exist_ok=True)
    conn = sqlite3.connect(DB_PATH, timeout=10.0)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA busy_timeout=10000")
    return conn


def init_db() -> None:
    with _connect() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS sessions (
                id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                jd TEXT NOT NULL,
                rubric_json TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS candidates (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                file TEXT NOT NULL,
                name TEXT NOT NULL,
                score INTEGER NOT NULL,
                verdict TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'unreviewed',
                notes TEXT NOT NULL DEFAULT '',
                data_json TEXT NOT NULL,
                UNIQUE(session_id, file)
            )
            """
        )


init_db()


def create_session(title: str, jd: str, rubric: Dict[str, Any]) -> str:
    sid = uuid.uuid4().hex[:12]
    with _connect() as conn:
        conn.execute(
            "INSERT INTO sessions (id, title, jd, rubric_json) VALUES (?, ?, ?, ?)",
            (sid, title or "Untitled Role", jd, json.dumps(rubric)),
        )
    return sid


def upsert_candidate(session_id: str, cand: Dict[str, Any]) -> None:
    with _connect() as conn:
        existing = conn.execute(
            "SELECT status, notes FROM candidates WHERE session_id = ? AND file = ?",
            (session_id, cand["file"]),
        ).fetchone()
        status = existing[0] if existing else cand.get("status", "unreviewed")
        notes = existing[1] if existing else cand.get("notes", "")
        cand_copy = {**cand, "status": status, "notes": notes}
        conn.execute(
            """
            INSERT INTO candidates (session_id, file, name, score, verdict, status, notes, data_json)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(session_id, file) DO UPDATE SET
                name = excluded.name,
                score = excluded.score,
                verdict = excluded.verdict,
                data_json = excluded.data_json
            """,
            (
                session_id,
                cand["file"],
                cand.get("name", cand["file"]),
                int(cand.get("score", 0)),
                cand.get("verdict", "reject"),
                status,
                notes,
                json.dumps(cand_copy),
            ),
        )


def list_sessions(limit: int = 20) -> List[Dict[str, Any]]:
    with _connect() as conn:
        rows = conn.execute(
            """
            SELECT s.id, s.title, s.created_at, COUNT(c.id) as cnt
            FROM sessions s
            LEFT JOIN candidates c ON c.session_id = s.id
            GROUP BY s.id
            ORDER BY s.created_at DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
    return [
        {"id": r[0], "title": r[1], "created_at": r[2], "candidate_count": r[3]}
        for r in rows
    ]


def get_session(session_id: str) -> Optional[Dict[str, Any]]:
    with _connect() as conn:
        row = conn.execute(
            "SELECT id, title, jd, rubric_json, created_at FROM sessions WHERE id = ?",
            (session_id,),
        ).fetchone()
        if not row:
            return None
        cand_rows = conn.execute(
            "SELECT status, notes, data_json FROM candidates WHERE session_id = ? ORDER BY score DESC",
            (session_id,),
        ).fetchall()
    candidates = []
    for status, notes, data_json in cand_rows:
        d = json.loads(data_json)
        d["status"] = status
        d["notes"] = notes
        candidates.append(d)
    return {
        "id": row[0],
        "title": row[1],
        "jd": row[2],
        "rubric": json.loads(row[3]),
        "created_at": row[4],
        "candidates": candidates,
    }


def delete_session(session_id: str) -> bool:
    with _connect() as conn:
        conn.execute("DELETE FROM candidates WHERE session_id = ?", (session_id,))
        cur = conn.execute("DELETE FROM sessions WHERE id = ?", (session_id,))
        return cur.rowcount > 0


def update_candidate_meta(
    session_id: str, file_name: str, status: Optional[str] = None, notes: Optional[str] = None
) -> bool:
    with _connect() as conn:
        row = conn.execute(
            "SELECT status, notes, data_json FROM candidates WHERE session_id = ? AND file = ?",
            (session_id, file_name),
        ).fetchone()
        if not row:
            return False
        new_status = status if status is not None else row[0]
        new_notes = notes if notes is not None else row[1]
        data = json.loads(row[2])
        data["status"] = new_status
        data["notes"] = new_notes
        conn.execute(
            "UPDATE candidates SET status = ?, notes = ?, data_json = ? WHERE session_id = ? AND file = ?",
            (new_status, new_notes, json.dumps(data), session_id, file_name),
        )
        return True
