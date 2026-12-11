"""Robust literary sentence splitter and verbatim-quote-to-sentence matcher."""

from __future__ import annotations

import re
from difflib import SequenceMatcher
from typing import Sequence

from src.text_ops import normalize_typography

# Common abbreviations that must not trigger a sentence boundary
_ABBREV_RE = re.compile(
    r"\b(Mr|Mrs|Ms|Dr|Prof|St|Sr|Jr|Rev|Capt|Lt|Col|Gen|Sgt|vs|etc|No|Mt|Ft|Inc|Ltd|Fig|Vol|Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)\.",
    re.IGNORECASE,
)
_MULTI_DOT_ABBREV_RE = re.compile(r"\b(e\.g|i\.e|a\.m|p\.m|U\.S|U\.K)\.", re.IGNORECASE)
_INITIAL_RE = re.compile(r"\b([A-Z])\.(?=\s+[A-Z])")
_DOT_TOKEN = "<DOT>"
_ELLIPSIS_TOKEN = "<ELLIPSIS>"

# Split after . ! ? (optionally followed by closing quote) when followed by space + quote/capital
_SPLIT_RE = re.compile(r'(?<=[.!?])(?:"|\')?(?=\s+(?:"|\')?[A-Z])')


def split_sentences(text: str) -> list[str]:
    """Normalize typography, collapse line breaks, and split continuous prose into clean sentences."""
    s = normalize_typography(re.sub(r"\s*\n+\s*", " ", text))
    if not s:
        return []

    # Protect ellipses, multi-dot abbreviations, honorifics, and single-letter initials
    prot = s.replace("...", _ELLIPSIS_TOKEN)
    prot = _MULTI_DOT_ABBREV_RE.sub(lambda m: m.group(0).replace(".", _DOT_TOKEN), prot)
    prot = _ABBREV_RE.sub(lambda m: m.group(1) + _DOT_TOKEN, prot)
    prot = _INITIAL_RE.sub(lambda m: m.group(1) + _DOT_TOKEN, prot)

    # Split cleanly, keeping any closing quote attached to the preceding sentence
    raw_parts = re.split(
        r'(?:(?<=[.!?])|(?<=[.!?]")|(?<=[.!?]\')|(?<=<ELLIPSIS>))\s+(?=["\']?[A-Z])',
        prot,
    )
    out: list[str] = []
    for part in raw_parts:
        restored = part.replace(_DOT_TOKEN, ".").replace(_ELLIPSIS_TOKEN, "...").strip()
        if restored:
            out.append(restored)
    return out


def is_complete_sentence(s: str) -> bool:
    s = s.strip()
    if len(s) < 12:
        return False
    return bool(re.search(r'[.!?]["\']?$', s))


def _norm_match_str(s: str) -> str:
    s = normalize_typography(s).lower()
    s = re.sub(r"[^a-z0-9\s']", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def match_quote_to_sentence_idx(
    quote: str, sentences: Sequence[str]
) -> tuple[int | None, float]:
    """Map a verbatim (or near-verbatim) quote back to 1-indexed sentence number + confidence [0..1]."""
    qn = _norm_match_str(quote)
    if len(qn) < 6:
        return None, 0.0

    norm_sents = [_norm_match_str(s) for s in sentences]

    # 1) Exact prefix match (strongest)
    prefix_hits = [i + 1 for i, sn in enumerate(norm_sents) if sn.startswith(qn) or qn.startswith(sn)]
    if len(prefix_hits) == 1:
        return prefix_hits[0], 1.0

    # 2) Exact substring match
    sub_hits = [i + 1 for i, sn in enumerate(norm_sents) if qn in sn or sn in qn]
    if len(sub_hits) == 1:
        return sub_hits[0], 0.98
    if len(sub_hits) > 1:
        # Disambiguate by highest length ratio
        best_i = max(sub_hits, key=lambda idx: SequenceMatcher(None, qn, norm_sents[idx - 1]).ratio())
        return best_i, 0.90

    # 3) Fuzzy prefix / sliding-window token overlap
    q_words = qn.split()
    best_idx: int | None = None
    best_score = 0.0
    for i, sn in enumerate(norm_sents):
        s_words = sn.split()
        # Compare against prefix of same word length AND full sentence
        k = min(len(q_words), len(s_words))
        pref_ratio = SequenceMatcher(None, qn, " ".join(s_words[: max(k + 2, 1)])).ratio()
        full_ratio = SequenceMatcher(None, qn, sn).ratio()
        overlap = len(set(q_words) & set(s_words)) / max(len(set(q_words)), 1)
        score = max(pref_ratio, full_ratio, 0.85 * overlap)
        if score > best_score:
            best_score = score
            best_idx = i + 1

    if best_idx is not None and best_score >= 0.65:
        return best_idx, float(best_score)
    return None, float(best_score)
