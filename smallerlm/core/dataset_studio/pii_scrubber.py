"""Zero-dependency local regex PII detector & redactor."""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Dict


_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b")
_PHONE_RE = re.compile(r"(?<!\d)(?:\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]\d{3}[-.\s]\d{4}(?!\d)")
_SSN_RE = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
_CC_CANDIDATE_RE = re.compile(r"\b(?:\d[ -]*?){13,19}\b")
_API_KEY_PATTERNS = (
    re.compile(r"\bsk-[A-Za-z0-9\-_]{16,}\b"),
    re.compile(r"\bhf_[A-Za-z0-9]{16,}\b"),
    re.compile(r"\bAIza[0-9A-Za-z\-_]{20,}\b"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"\bghp_[A-Za-z0-9]{20,}\b"),
)


def _luhn_valid(digits: str) -> bool:
    if not (13 <= len(digits) <= 19) or not digits.isdigit():
        return False
    total = 0
    reverse = digits[::-1]
    for idx, ch in enumerate(reverse):
        n = int(ch)
        if idx % 2 == 1:
            n *= 2
            if n > 9:
                n -= 9
        total += n
    return total % 10 == 0


@dataclass
class ScrubResult:
    text: str
    counts: Dict[str, int] = field(default_factory=dict)

    @property
    def total_redactions(self) -> int:
        return sum(self.counts.values())


def scrub_pii(text: str) -> ScrubResult:
    """Detect and redact emails, phones, SSNs, credit cards, and API keys."""
    counts: Dict[str, int] = {
        "email": 0,
        "phone": 0,
        "ssn": 0,
        "credit_card": 0,
        "api_key": 0,
    }

    out = text

    for pat in _API_KEY_PATTERNS:
        out, n = pat.subn("[REDACTED_API_KEY]", out)
        counts["api_key"] += n

    out, n = _EMAIL_RE.subn("[REDACTED_EMAIL]", out)
    counts["email"] += n

    out, n = _SSN_RE.subn("[REDACTED_SSN]", out)
    counts["ssn"] += n

    out, n = _PHONE_RE.subn("[REDACTED_PHONE]", out)
    counts["phone"] += n

    def _replace_cc(match: re.Match[str]) -> str:
        raw = match.group(0)
        digits = re.sub(r"[ -]", "", raw)
        if _luhn_valid(digits):
            counts["credit_card"] += 1
            return "[REDACTED_CC]"
        return raw

    out = _CC_CANDIDATE_RE.sub(_replace_cc, out)
    return ScrubResult(text=out, counts=counts)
