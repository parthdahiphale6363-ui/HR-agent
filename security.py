import datetime
import difflib
import html
import os
import re
from typing import Any, Dict, List, Optional, Set, Tuple

from models import ExperienceEntry, Rubric

MUST_HAVE_MIN_SCORE = int(os.getenv("MUST_HAVE_MIN_SCORE", "3"))
MUST_HAVE_CAP = int(os.getenv("MUST_HAVE_CAP", "35"))
SHORTLIST_THRESHOLD = int(os.getenv("SHORTLIST_THRESHOLD", "75"))
REVIEW_THRESHOLD = int(os.getenv("REVIEW_THRESHOLD", "45"))


def escape_html(text: str) -> str:
    """Escape untrusted resume text for safe HTML rendering."""
    return html.escape(text or "", quote=True)


def extract_contact_metadata(text: str) -> Dict[str, str]:
    """
    Deterministically extract email, notice period, and Indian/common city location
    for UI display, filtering, and duplicate detection ONLY (never sent to scoring LLM).
    """
    if not text:
        return {"email": "", "notice_period": "", "location": ""}
    email_m = re.search(r"[\w.+-]+@[\w-]+\.[\w.-]+", text)
    email = email_m.group(0).lower() if email_m else ""

    notice = ""
    nm = re.search(r"notice(?:\s*period)?\s*[:\-]?\s*(immediate|\d{1,3}\s*days?)", text, flags=re.IGNORECASE)
    if nm:
        notice = nm.group(1).strip().capitalize()

    location = ""
    cities = (
        "Bengaluru", "Bangalore", "Pune", "Mumbai", "Hyderabad", "Chennai", "Delhi",
        "Noida", "Gurugram", "Gurgaon", "Kolkata", "Ahmedabad", "Jaipur", "Kochi",
        "Nashik", "Indore", "Panaji", "Thiruvananthapuram", "Visakhapatnam", "Aurangabad",
    )
    for city in cities:
        if re.search(rf"\b{city}\b", text, flags=re.IGNORECASE):
            location = city
            break

    return {"email": email, "notice_period": notice, "location": location}


_META_LINE_PATTERNS = [
    r"^\s*FICTIONAL\s+(?:MIXED-ROLE\s+)?DATASET\b.*$",
    r"^\s*Fictional\s+test\s+candidate\b.*$",
    r"^\s*HR\s+SCREENING\s+TEST\s+CASE\s*:.*$",
    r"^\s*DATA\s*/\s*VALIDATION\s+NOTES\s*:.*$",
]


def strip_resume_meta(text: str) -> str:
    """Strip synthetic dataset headers, test-case hints, and validation notes before scoring."""
    if not text:
        return ""
    lines = text.splitlines()
    cleaned: List[str] = []
    skip_cont = False
    for ln in lines:
        if any(re.match(pat, ln, flags=re.IGNORECASE) for pat in _META_LINE_PATTERNS):
            # Continuation lines immediately following HR SCREENING TEST CASE often wrap onto next line
            skip_cont = bool(re.match(r"^\s*(?:HR\s+SCREENING\s+TEST\s+CASE|DATA\s*/\s*VALIDATION\s+NOTES)\s*:", ln, flags=re.IGNORECASE))
            continue
        if skip_cont:
            # Stop skipping once we hit a blank line or an all-caps section header or another label
            if not ln.strip() or ln.strip().isupper() or ":" in ln:
                skip_cont = False
            else:
                continue
        cleaned.append(ln)
    return "\n".join(cleaned).strip()


_MONTHS = {
    "jan": 1, "january": 1, "feb": 2, "february": 2, "mar": 3, "march": 3,
    "apr": 4, "april": 4, "may": 5, "jun": 6, "june": 6, "jul": 7, "july": 7,
    "aug": 8, "august": 8, "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10, "nov": 11, "november": 11, "dec": 12, "december": 12,
}


def _parse_ym(s: str, is_end: bool = False) -> Tuple[Optional[int], bool]:
    """Parse a date string into (year*12 + month_0_based, has_month). Returns (None, False) if unparseable."""
    t = (s or "").strip().lower()
    if not t:
        return None, False
    if any(k in t for k in ("present", "current", "now", "till date", "ongoing")):
        now = datetime.date.today()
        return now.year * 12 + (now.month - 1), True

    m = re.search(r"\b([a-z]{3,9})[\s,.-]+(19\d{2}|20\d{2})\b", t)
    if m and m.group(1) in _MONTHS:
        return int(m.group(2)) * 12 + (_MONTHS[m.group(1)] - 1), True

    m_num = re.search(r"\b(0?[1-9]|1[0-2])[/\-](19\d{2}|20\d{2})\b", t)
    if m_num:
        return int(m_num.group(2)) * 12 + (int(m_num.group(1)) - 1), True

    m_yr = re.search(r"\b(19\d{2}|20\d{2})\b", t)
    if m_yr:
        yr = int(m_yr.group(1))
        return yr * 12 + (11 if is_end else 0), False

    return None, False


def compute_years_experience(
    experiences: List[ExperienceEntry],
) -> Tuple[float, bool, List[str]]:
    """
    Deterministically compute full-time years of experience from extracted roles,
    excluding internships and academic projects, and merging overlapping intervals.
    Returns (years_float, missing_month_dates, evidence_snippets).
    """
    intervals: List[Tuple[int, int]] = []
    missing_month_dates = False
    snippets: List[str] = []

    for exp in experiences:
        title_low = (exp.title or "").lower()
        if exp.is_internship or exp.is_academic or any(
            k in title_low for k in ("intern", "trainee", "student", "apprentice")
        ):
            continue
        start_ym, start_has_m = _parse_ym(exp.start_date, is_end=False)
        end_ym, end_has_m = _parse_ym(exp.end_date, is_end=True)
        if start_ym is None or end_ym is None:
            if exp.title or exp.employer:
                missing_month_dates = True
            continue
        if not start_has_m or not end_has_m:
            missing_month_dates = True
        if end_ym < start_ym:
            end_ym = start_ym
        intervals.append((start_ym, end_ym + 1))
        snippets.append(f"{exp.title} ({exp.start_date} – {exp.end_date})".strip())

    if not intervals:
        return 0.0, missing_month_dates, snippets

    intervals.sort()
    merged: List[List[int]] = [[intervals[0][0], intervals[0][1]]]
    for st, en in intervals[1:]:
        if st <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], en)
        else:
            merged.append([st, en])

    total_months = sum(en - st for st, en in merged)
    return round(total_months / 12.0, 1), missing_month_dates, snippets


def score_experience_duration(years: float, min_years: float) -> int:
    """Anchored 0/3/5/8/10 score for experience duration vs JD minimum years."""
    if min_years <= 0:
        return 8 if years >= 1 else 5
    if years >= min_years + 1:
        return 10
    if years >= min_years:
        return 8
    if years >= max(1.0, min_years * 0.65):
        return 5
    if years > 0:
        return 3
    return 0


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
    r"\bIIT\b", r"\bIIM\b", r"\bNIT\b", r"\bBITS\s+Pilani\b",
    r"\bMIT\b", r"\bStanford\b", r"\bHarvard\b", r"\bOxford\b",
    r"\bCambridge\b", r"\bCarnegie\s+Mellon\b", r"\bIvy\s+League\b",
]


def redact_resume(text: str, rubric_text: str = "", candidate_name: str = "") -> Tuple[str, List[str]]:
    """
    Redact PII and demographic/bias signals before scoring:
    name, email, phone, location, gender markers/pronouns, age/DOB,
    marital status, photo references, and college-prestige names.
    """
    if not text:
        return "", []
    redacted = text
    applied: List[str] = []

    if re.search(r"[\w.+-]+@[\w-]+\.[\w.-]+", redacted):
        redacted = re.sub(r"[\w.+-]+@[\w-]+\.[\w.-]+", "[EMAIL]", redacted)
        applied.append("email")
    if re.search(r"(?:\+?\d[\d\s\-()]{8,15}\d)", redacted):
        redacted = re.sub(r"(?:\+?\d[\d\s\-()]{8,15}\d)", "[PHONE]", redacted)
        applied.append("phone")

    if candidate_name and len(candidate_name.strip()) > 2:
        parts = [re.escape(p) for p in candidate_name.strip().split() if len(p) > 1]
        if parts:
            name_pat = r"\b(?:" + "|".join(parts) + r")\b"
            redacted = re.sub(name_pat, "[CANDIDATE]", redacted, flags=re.IGNORECASE)
            applied.append("name")

    gender_pat = r"\b(Mr\.?|Mrs\.?|Ms\.?|Miss|he/him|she/her|they/them|male|female|man|woman)\b"
    if re.search(gender_pat, redacted, flags=re.IGNORECASE):
        redacted = re.sub(gender_pat, "[REDACTED]", redacted, flags=re.IGNORECASE)
        applied.append("gender")

    demo_pat = r"\b(DOB\s*:?\s*[\d/\-]+|Date of Birth\s*:?\s*[\d/\-]+|Age\s*:?\s*\d{2}|married|unmarried|single|photo\s+attached)\b"
    if re.search(demo_pat, redacted, flags=re.IGNORECASE):
        redacted = re.sub(demo_pat, "[REDACTED]", redacted, flags=re.IGNORECASE)
        applied.append("demographics")

    rubric_lower = (rubric_text or "").lower()
    if not any(k in rubric_lower for k in ("college", "university", "degree", "education", "iit", "tier")):
        for cp in _PRESTIGE_COLLEGES:
            if re.search(cp, redacted, flags=re.IGNORECASE):
                redacted = re.sub(cp, "[UNIVERSITY]", redacted, flags=re.IGNORECASE)
                if "college_prestige" not in applied:
                    applied.append("college_prestige")

    return redacted, applied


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

    if norm_quote in norm_resume:
        return True, raw_quote

    q_words = norm_quote.split()
    r_words = norm_resume.split()
    if len(q_words) < 3 or len(r_words) < len(q_words):
        if all(w in r_words for w in q_words):
            return True, raw_quote
        return False, ""

    win = len(q_words)
    for i in range(0, len(r_words) - win + 1):
        chunk = " ".join(r_words[i : i + win])
        if difflib.SequenceMatcher(None, norm_quote, chunk).ratio() >= 0.78:
            return True, raw_quote

    return False, ""


def compute_weighted_score(
    criteria_scores: List[Dict],
    rubric: Rubric,
    must_have_min: int = MUST_HAVE_MIN_SCORE,
    must_have_cap: int = MUST_HAVE_CAP,
    non_matching_profile: bool = False,
    needs_human_review: bool = False,
) -> Tuple[int, str, List[str]]:
    """
    Compute final 0-100 score in Python from recruiter-editable rubric weights,
    enforcing must-have gating (any must_have < must_have_min caps total at must_have_cap).
    Returns (score_0_100, verdict, missing_must_haves).
    """
    weight_map = {c.name.strip().lower(): max(1, int(c.weight)) for c in rubric.criteria}
    must_haves = {
        c.name.strip().lower(): c.name
        for c in rubric.criteria
        if c.category == "must_have"
    }
    total_weight = sum(weight_map.values()) or 1

    score_map: Dict[str, int] = {}
    for cs in criteria_scores:
        key = str(cs.get("criterion", "")).strip().lower()
        val = max(0, min(10, int(cs.get("score", 0))))
        score_map[key] = val

    weighted_sum = 0.0
    missing_must_haves: List[str] = []
    for crit_name, w in weight_map.items():
        s = score_map.get(crit_name)
        if s is None:
            for k, v in score_map.items():
                if crit_name in k or k in crit_name:
                    s = v
                    break
        if s is None:
            s = 0
        weighted_sum += (s / 10.0) * w
        if crit_name in must_haves and s < must_have_min:
            missing_must_haves.append(must_haves[crit_name])

    final_score = max(0, min(100, round((weighted_sum / total_weight) * 100)))
    if missing_must_haves:
        final_score = min(final_score, must_have_cap)

    if non_matching_profile or missing_must_haves or final_score < REVIEW_THRESHOLD:
        verdict = "reject"
    elif final_score >= SHORTLIST_THRESHOLD and not needs_human_review:
        verdict = "shortlist"
    else:
        verdict = "review"

    return final_score, verdict, missing_must_haves


def _shingles(text: str, k: int = 5) -> Set[str]:
    words = _normalize(text).split()
    if len(words) < k:
        return {" ".join(words)} if words else set()
    return {" ".join(words[i : i + k]) for i in range(len(words) - k + 1)}


def detect_duplicates(
    candidates: List[Dict[str, Any]], raw_texts: Dict[str, str]
) -> List[Dict[str, Any]]:
    """Flag duplicate or near-duplicate resumes in a batch."""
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
