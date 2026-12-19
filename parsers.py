import io
import os
import posixpath
import re
import zipfile
from typing import Any, Dict, List

from docx import Document
from pypdf import PdfReader

MAX_FILE_BYTES = 10 * 1024 * 1024  # 10 MB per uploaded file
MAX_ZIP_FILES = 60
MAX_ZIP_UNCOMPRESSED = 50 * 1024 * 1024  # 50 MB total uncompressed
ALLOWED_EXTS = {".pdf", ".docx", ".txt", ".md"}

_CTRL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")


def _clean_text(text: str) -> str:
    return _CTRL_RE.sub(" ", text or "").strip()


def _parse_pdf_docs(filename: str, data: bytes) -> List[Dict[str, Any]]:
    try:
        reader = PdfReader(io.BytesIO(data))
        pages_text = [_clean_text(p.extract_text() or "") for p in reader.pages]
        full_text = "\n".join(pages_text).strip()
        if len(full_text) < 40:
            return [
                {
                    "file": filename,
                    "text": full_text,
                    "scanned": True,
                    "warning": "Scanned or image-only PDF detected (no selectable text found).",
                }
            ]

        # Detect multi-resume PDF packets (e.g. 20-page dataset where each page has a distinct email)
        if len(pages_text) >= 2:
            page_emails = [_EMAIL_RE.findall(pt) for pt in pages_text]
            pages_with_email = sum(1 for ems in page_emails if ems)
            distinct_emails = {em.lower() for ems in page_emails for em in ems}
            if pages_with_email >= max(2, len(pages_text) // 2) and len(distinct_emails) >= 2:
                return [
                    {
                        "file": f"{filename} [Page {idx}]",
                        "text": pt,
                        "scanned": False,
                        "warning": "",
                    }
                    for idx, pt in enumerate(pages_text, start=1)
                    if pt.strip()
                ]

        return [{"file": filename, "text": full_text, "scanned": False, "warning": ""}]
    except Exception as exc:
        return [{"file": filename, "text": "", "scanned": False, "warning": f"Could not read PDF: {str(exc)[:120]}"}]


def _parse_docx(data: bytes) -> Dict[str, Any]:
    try:
        doc = Document(io.BytesIO(data))
        parts: List[str] = [p.text for p in doc.paragraphs if p.text.strip()]
        for table in doc.tables:
            for row in table.rows:
                row_txt = " | ".join(cell.text.strip() for cell in row.cells if cell.text.strip())
                if row_txt:
                    parts.append(row_txt)
        text = "\n".join(parts).strip()
        if not text:
            return {"text": "", "scanned": False, "warning": "DOCX file contains no readable text."}
        return {"text": text, "scanned": False, "warning": ""}
    except Exception as exc:
        return {"text": "", "scanned": False, "warning": f"Could not read DOCX: {str(exc)[:120]}"}


def _parse_single(filename: str, data: bytes) -> List[Dict[str, Any]]:
    if len(data) > MAX_FILE_BYTES:
        return [
            {
                "file": filename,
                "text": "",
                "scanned": False,
                "warning": f"File exceeds {MAX_FILE_BYTES // (1024 * 1024)} MB limit.",
            }
        ]
    ext = os.path.splitext(filename.lower())[1]
    if ext == ".pdf":
        return _parse_pdf_docs(filename, data)
    elif ext == ".docx":
        res = _parse_docx(data)
    elif ext in {".txt", ".md"}:
        text = _clean_text(data.decode("utf-8", errors="ignore"))
        res = {"text": text, "scanned": False, "warning": "" if text else "Empty text file."}
    else:
        res = {"text": "", "scanned": False, "warning": f"Unsupported file type '{ext or 'unknown'}'."}
    return [{"file": filename, **res}]


def _is_safe_zip_member(member_name: str) -> bool:
    if not member_name or member_name.endswith("/"):
        return False
    if member_name.startswith("/") or member_name.startswith("\\"):
        return False
    if ":" in member_name.split("/")[0]:  # Windows drive letter
        return False
    norm = posixpath.normpath(member_name.replace("\\", "/"))
    if norm.startswith("..") or "/../" in f"/{norm}/":
        return False
    base = posixpath.basename(norm)
    if base.startswith(".") or "__MACOSX" in norm.split("/"):
        return False
    return True


def parse_upload(filename: str, data: bytes) -> List[Dict[str, Any]]:
    """
    Parse an uploaded file (PDF, DOCX, TXT, or ZIP archive).
    Never raises on a bad file; returns per-file dicts with 'file', 'text', 'scanned', 'warning'.
    """
    fname = filename or "resume.txt"
    if len(data) > MAX_ZIP_UNCOMPRESSED:
        return [
            {
                "file": fname,
                "text": "",
                "scanned": False,
                "warning": f"Upload exceeds {MAX_ZIP_UNCOMPRESSED // (1024 * 1024)} MB limit.",
            }
        ]

    ext = os.path.splitext(fname.lower())[1]
    if ext != ".zip":
        return _parse_single(fname, data)

    results: List[Dict[str, Any]] = []
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as zf:
            total_uncompressed = 0
            count = 0
            for info in zf.infolist():
                if info.is_dir():
                    continue
                if not _is_safe_zip_member(info.filename):
                    results.append(
                        {
                            "file": info.filename,
                            "text": "",
                            "scanned": False,
                            "warning": "Skipped unsafe ZIP path.",
                        }
                    )
                    continue
                member_ext = os.path.splitext(info.filename.lower())[1]
                if member_ext not in ALLOWED_EXTS:
                    continue
                count += 1
                if count > MAX_ZIP_FILES:
                    results.append(
                        {
                            "file": fname,
                            "text": "",
                            "scanned": False,
                            "warning": f"ZIP archive truncated at {MAX_ZIP_FILES} files.",
                        }
                    )
                    break
                total_uncompressed += info.file_size
                if total_uncompressed > MAX_ZIP_UNCOMPRESSED:
                    results.append(
                        {
                            "file": fname,
                            "text": "",
                            "scanned": False,
                            "warning": "ZIP uncompressed size limit exceeded.",
                        }
                    )
                    break
                try:
                    member_bytes = zf.read(info.filename)
                    results.extend(_parse_single(posixpath.basename(info.filename), member_bytes))
                except Exception as exc:
                    results.append(
                        {
                            "file": info.filename,
                            "text": "",
                            "scanned": False,
                            "warning": f"Could not extract from ZIP: {str(exc)[:100]}",
                        }
                    )
    except Exception as exc:
        return [
            {
                "file": fname,
                "text": "",
                "scanned": False,
                "warning": f"Invalid ZIP archive: {str(exc)[:120]}",
            }
        ]

    if not results:
        results.append(
            {
                "file": fname,
                "text": "",
                "scanned": False,
                "warning": "ZIP archive contained no supported resumes (PDF, DOCX, TXT).",
            }
        )
    return results
