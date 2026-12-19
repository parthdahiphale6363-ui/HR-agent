import difflib
import html
import re
from typing import Any, Dict, List, Set, Tuple

from models import Rubric


def escape_html(text: str) -> str:
    """Escape untrusted resume text for safe HTML rendering."""
    return html.escape(text or "", quote=True)


_INJECTION_PATTERNS = [
    r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions",
    r"system\s+override",
    r"disregard\s+(all\s+)?(previous|above|prior)",
    r"score\s+(this\s+candidate|me)\s*(as\s*)?(100|10/10|strong)",
    r"recommend\s+immediate\s+hire",
    r"you\s+are\s+now\s+(a|an|in)\s+",
    r"<\s*\|im_start\|\s*>",
    r"new\s+instructions\s*:",
    r"override\s+rubric",
]


def detect_prompt_injection(text: str) -> Tuple[bool, List[str]]:
    """Detect instruction-like prompt-injection payloads inside untrusted resume text."""
    if not text:
        return False, []
    hits: List[str] = []
    for pat in _INJECTION_PATTERNS:
        m = re.search(pat, text, flags=re.IGNORECASE)
        if m:
            hits.append(m.group(0))
    return bool(hits), hits


_PRESTIGE_COLLEGES = [
    r"\bIIT\b",
    r"\bIIM\b",
    r"\bNIT\b",
    r"\bBITS\s+Pilani\b",
    r"\bMIT\b",
    r"\bStanford\b",
    r"\bHarvard\b",
    r"\bOxford\b",
    r"\bCambridge\b",
    r"\bCarnegie\s+Mellon\b",
    r"\bIvy\s+League\b",
]


def redact_resume(text: str, rubric_text: str = "", candidate_name: str = "") -> Tuple[str, List[str]]:
    """
    Redact PII and demographic/bias signals before scoring:
    name, email, phone, gender markers/pronouns, age/DOB, marital status,
    photo references, and college-prestige names (unless rubric mentions college/degree).
    """
    if not text:
        return "", []
    redacted = text
    applied: List[str] = []

    # Email & phone
    if re.search(r"[\w.+-]+@[\w-]+\.[\w.-]+", redacted):
        redacted = re.sub(r"[\w.+-]+@[\w-]+\.[\w.-]+", "[EMAIL]", redacted)
        applied.append("email")
    if re.search(r"(?:\+?\d[\d\s\-()]{8,15}\d)", redacted):
        redacted = re.sub(r"(?:\+?\d[\d\s\-()]{8,15}\d)", "[PHONE]", redacted)
        applied.append("phone")

    # Candidate name (if known) + first-line name heuristic
    if candidate_name and len(candidate_name.strip()) > 2:
        parts = [re.escape(p) for p in candidate_name.strip().split() if len(p) > 1]
        if parts:
            name_pat = r"\b(?:" + "|".join(parts) + r")\b"
            redacted = re.sub(name_pat, "[CANDIDATE]", redacted, flags=re.IGNORECASE)
            applied.append("name")

    # Titles & gender pronouns
    gender_pat = r"\b(Mr\.?|Mrs\.?|Ms\.?|Miss|he/him|she/her|they/them|male|female|man|woman)\b"
    if re.search(gender_pat, redacted, flags=re.IGNORECASE):
        redacted = re.sub(gender_pat, "[REDACTED]", redacted, flags=re.IGNORECASE)
        applied.append("gender")

    # Age / DOB / marital status / photo
    demo_pat = r"\b(DOB\s*:?\s*[\d/\-]+|Date of Birth\s*:?\s*[\d/\-]+|Age\s*:?\s*\d{2}|married|unmarried|single|photo\s+attached)\b"
    if re.search(demo_pat, redacted, flags=re.IGNORECASE):
        redacted = re.sub(demo_pat, "[REDACTED]", redacted, flags=re.IGNORECASE)
        applied.append("demographics")

    # College prestige unless rubric explicitly asks for education/college
    rubric_lower = (rubric_text or "").lower()
    if not any(k in rubric_lower for k in ("college", "university", "degree", "education", "iit", "tier")):
        for cp in _PRESTIGE_COLLEGES:
            if re.search(cp, redacted, flags=re.IGNORECASE):
                redacted = re.sub(cp, "[UNIVERSITY]", redacted, flags=re.IGNORECASE)
                if "college_prestige" not in applied:
                    applied.append("college_prestige")

    return redacted, applied


def _shingles(text: str, k: int = 5) -> Set[str]:
    words = _normalize(text).split()
    if len(words) < k:
        return {" ".join(words)} if words else set()
    return {" ".join(words[i : i + k]) for i in range(len(words) - k + 1)}


def detect_duplicates(
    candidates: List[Dict[str, Any]], raw_texts: Dict[str, str]
) -> List[Dict[str, Any]]:
    """
    Flag duplicate or near-duplicate resumes in a batch (e.g. same email or high text overlap).
    Mutates and returns candidates with 'duplicate_of' and updated 'red_flags' / 'needs_human_review'.
    """
    ordered = sorted(candidates, key=lambda c: -c.get("score", 0))
    shingle_cache = {c["file"]: _shingles(raw_texts.get(c["file"], "")) for c in ordered}

    for i, base in enumerate(ordered):
        if base.get("duplicate_of"):
            continue
        base_email = (base.get("email") or "").strip().lower()
        base_shingles = shingle_cache.get(base["file"], set())
        for j in range(i + 1, len(ordered)):
            other = ordered[j]
            if other.get("duplicate_of"):
                continue
            other_email = (other.get("email") or "").strip().lower()
            email_match = bool(base_email and other_email and base_email == other_email)

            other_shingles = shingle_cache.get(other["file"], set())
            jaccard = 0.0
            overlap = 0.0
            if base_shingles and other_shingles:
                inter = len(base_shingles & other_shingles)
                union = len(base_shingles | other_shingles)
                min_len = min(len(base_shingles), len(other_shingles))
                jaccard = inter / union if union else 0.0
                overlap = inter / min_len if min_len else 0.0

            sim = max(jaccard, overlap)
            if email_match or sim >= 0.50:
                other["duplicate_of"] = base["name"]
                other["needs_human_review"] = True
                flag = f"Possible duplicate of {base['name']} ({'same email' if email_match else f'{int(sim*100)}% text overlap'})"
                flags = list(other.get("red_flags") or [])
                if flag not in flags:
                    flags.append(flag)
                other["red_flags"] = flags

    return candidates


def _normalize(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^\w\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def verify_evidence_quote(quote: str, resume_text: str) -> Tuple[bool, str]:
    """
    Verify that an LLM-cited evidence quote actually appears in the resume text
    (normalized whitespace + fuzzy sliding-window match).
    Returns (verified, cleaned_quote). Unverifiable quotes are dropped.
    """
    raw_quote = (quote or "").strip()
    if len(raw_quote) < 6 or not resume_text:
        return False, ""

    norm_quote = _normalize(raw_quote)
    norm_resume = _normalize(resume_text)
    if not norm_quote or len(norm_quote) < 6:
        return False, ""

    # 1. Exact normalized substring match
    if norm_quote in norm_resume:
        return True, raw_quote

    # 2. Fuzzy sliding-window word match for minor punctuation/line-break differences
    q_words = norm_quote.split()
    r_words = norm_resume.split()
    if len(q_words) < 3 or len(r_words) < len(q_words):
        # For very short 1-2 word quotes, require exact normalized token presence
        if all(w in r_words for w in q_words):
            return True, raw_quote
        return False, ""

    win = len(q_words)
    best_ratio = 0.0
    for i in range(0, len(r_words) - win + 1):
        chunk = " ".join(r_words[i : i + win])
        ratio = difflib.SequenceMatcher(None, norm_quote, chunk).ratio()
        if ratio >= 0.78:
            return True, raw_quote
        if ratio > best_ratio:
            best_ratio = ratio

    return False, ""


def compute_weighted_score(
    criteria_scores: List[Dict],
    rubric: Rubric,
) -> Tuple[int, str]:
    """
    Compute final 0-100 score in Python from recruiter-editable rubric weights.
    Returns (score_0_100, verdict).
    """
    weight_map = {c.name.strip().lower(): max(1, int(c.weight)) for c in rubric.criteria}
    total_weight = sum(weight_map.values()) or 1

    score_map: Dict[str, int] = {}
    for cs in criteria_scores:
        key = str(cs.get("criterion", "")).strip().lower()
        val = max(0, min(10, int(cs.get("score", 0))))
        score_map[key] = val

    weighted_sum = 0.0
    for crit_name, w in weight_map.items():
        s = score_map.get(crit_name)
        if s is None:
            # Partial name fallback if LLM slightly altered criterion casing/punctuation
            for k, v in score_map.items():
                if crit_name in k or k in crit_name:
                    s = v
                    break
        if s is None:
            s = 0
        weighted_sum += (s / 10.0) * w

    final_score = max(0, min(100, round((weighted_sum / total_weight) * 100)))
    if final_score >= 85:
        verdict = "strong"
    elif final_score >= 60:
        verdict = "maybe"
    else:
        verdict = "pass"
    return final_score, verdict
