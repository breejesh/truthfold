"""Text normalization and shingling for ClaimFold (word 3-grams + CJK char 5-grams)."""

import re
import unicodedata
import zlib
from typing import Set

URL_RE = re.compile(r"https?://\S+")
LATIN_TOK_RE = re.compile(r"[a-z0-9]+")
CJK_RE = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff]")


def normalize_text(text: str) -> str:
    """Apply NFKC normalization, lowercase, and whitespace collapse."""
    if not text:
        return ""
    norm = unicodedata.normalize("NFKC", text).lower()
    return " ".join(norm.split())


def shingle_text(text: str, word_k: int = 3, cjk_k: int = 5) -> Set[int]:
    """Extract 32-bit hashed shingles: word 3-grams for Latin text, char 5-grams for CJK.

    Normalized URLs are preserved as tokens so scam clusters sharing a phishing
    domain still match even when surrounding copy is edited.
    """
    norm = normalize_text(text)
    if not norm:
        return set()

    urls = [u.rstrip(").,;!?") for u in URL_RE.findall(norm)]
    body = URL_RE.sub(" ", norm)

    shingles: Set[int] = set()

    # Latin / alphanumeric word k-grams
    toks = LATIN_TOK_RE.findall(body) + urls
    if len(toks) >= word_k:
        for i in range(len(toks) - word_k + 1):
            gram = " ".join(toks[i : i + word_k])
            shingles.add(zlib.crc32(gram.encode("utf-8")) & 0xFFFFFFFF)

    # CJK character 5-grams (addresses Check-In 1 Appendix A Japanese scam clusters)
    cjk_chars = "".join(CJK_RE.findall(body))
    if len(cjk_chars) >= cjk_k:
        for i in range(len(cjk_chars) - cjk_k + 1):
            gram = cjk_chars[i : i + cjk_k]
            shingles.add(zlib.crc32(("cjk:" + gram).encode("utf-8")) & 0xFFFFFFFF)

    # Fallback: if a short post only carries URLs (e.g. 1-2 tokens + URL)
    if not shingles and urls:
        for u in urls:
            shingles.add(zlib.crc32(("url:" + u).encode("utf-8")) & 0xFFFFFFFF)

    return shingles


def exact_jaccard(a: Set[int], b: Set[int]) -> float:
    """Compute exact Jaccard similarity |A cap B| / |A cup B|."""
    if not a or not b:
        return 0.0
    inter = len(a & b)
    union = len(a) + len(b) - inter
    return inter / union if union > 0 else 0.0
