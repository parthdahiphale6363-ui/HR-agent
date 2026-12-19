import difflib
import html
import re
from typing import Dict, List, Tuple

from models import Rubric


def escape_html(text: str) -> str:
    """Escape untrusted resume text for safe HTML rendering."""
    return html.escape(text or "", quote=True)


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
