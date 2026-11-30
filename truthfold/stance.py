"""Stance guard for Rep Verify (borderline case: quote-to-debunk and negation).

A post that quotes a scam in order to debunk it ("This 'free BTC giveaway' is fake") shares
most of its shingles with the scam itself. Jaccard alone would fold it into the scam's
cluster and hand it the scam's correction note. The guard compares a small stance
signature on both sides of every verified pair and refuses the match when they differ.

The signature is deliberately crude and conservative: a mismatch only ever splits a pair,
so its errors cost recall (an extra singleton), never carry-over safety (F3).
"""

import re
from typing import FrozenSet

from .shingle import normalize_text

# Tokens that flip or frame a claim. Kept short so ordinary scam copy rarely trips them.
STANCE_TOKENS = frozenset(
    {
        "not", "no", "never", "isn't", "isnt", "aren't", "arent", "wasn't", "wasnt",
        "doesn't", "doesnt", "don't", "dont", "fake", "false", "hoax", "scam", "phishing",
        "misleading", "debunked", "beware", "warning", "impersonating", "impersonator",
    }
)
_TOKEN_RE = re.compile(r"[a-z0-9']+")
_QUOTE_SPAN_RE = re.compile(r"[\"“”「」'‘’]([^\"“”「」]{12,})[\"“”「」'‘’]")


def stance_signature(text: str) -> FrozenSet[str]:
    """Return the stance markers in a post plus a QUOTE flag for long quoted spans."""
    norm = normalize_text(text)
    marks = {t for t in _TOKEN_RE.findall(norm) if t in STANCE_TOKENS}
    quoted = sum(len(m) for m in _QUOTE_SPAN_RE.findall(norm))
    if norm and quoted >= 0.4 * len(norm):
        marks.add("QUOTE")
    return frozenset(marks)


def stance_compatible(a: FrozenSet[str], b: FrozenSet[str]) -> bool:
    """Two posts may share a verdict only when their stance markers agree exactly."""
    return a == b
