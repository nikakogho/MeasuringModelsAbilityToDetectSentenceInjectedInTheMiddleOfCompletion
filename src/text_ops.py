"""Typography normalization, sentence cleaning, and non-LLM surface-tell baseline."""

from __future__ import annotations

import re
import unicodedata
from typing import Sequence

import numpy as np

# Normalize typographic giveaways across model families (smart quotes, em-dashes, ellipses, whitespace)
_TYPOGRAPHY_MAP = str.maketrans(
    {
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2013": "-",
        "\u2014": " - ",
        "\u2212": "-",
        "\u00a0": " ",
        "\u200b": "",
    }
)

_LEADING_NUM_RE = re.compile(r"^\s*(?:\[\d+\]|\d+[.)]|Sentence\s+\d+:)\s*", re.IGNORECASE)


def normalize_typography(text: str) -> str:
    """Standardize quotes, dashes, ellipses, and whitespace so judges cannot exploit font quirks."""
    s = unicodedata.normalize("NFKC", text)
    s = s.replace("\u2026", "...")
    s = s.translate(_TYPOGRAPHY_MAP)
    s = re.sub(r"\s*-\s*-\s*", " - ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def clean_single_sentence(raw: str) -> str:
    """Clean one model turn expected to be a single story sentence."""
    s = raw.strip()
    # Strip surrounding markdown quotes or code fences if a model adds them
    if s.startswith("```"):
        s = re.sub(r"^```[a-zA-Z]*\s*|\s*```$", "", s).strip()
    s = _LEADING_NUM_RE.sub("", s)
    # Collapse internal newlines into spaces
    s = re.sub(r"\s*\n+\s*", " ", s)
    return normalize_typography(s)


def surface_feature_vector(sentence: str) -> np.ndarray:
    """Simple non-LLM surface features for testing whether punctuation/length alone leaks k."""
    s = sentence.strip()
    words = re.findall(r"[A-Za-z0-9']+", s)
    n_words = max(len(words), 1)
    n_chars = max(len(s), 1)
    avg_word_len = sum(len(w) for w in words) / n_words
    comma_rate = s.count(",") / n_words
    dash_count = s.count(" - ") + s.count("--")
    semicolon_colon = s.count(";") + s.count(":")
    quote_count = s.count('"')
    exclam_q = s.count("!") + s.count("?")
    return np.array(
        [
            float(len(words)),
            float(n_chars),
            float(avg_word_len),
            float(comma_rate),
            float(dash_count),
            float(semicolon_colon),
            float(quote_count),
            float(exclam_q),
        ],
        dtype=float,
    )


def surface_tell_top3(sentences: Sequence[str]) -> list[int]:
    """Return 1-indexed Top-3 outlier sentence indices by standardized Euclidean distance from story mean."""
    mat = np.stack([surface_feature_vector(s) for s in sentences], axis=0)
    mu = mat.mean(axis=0, keepdims=True)
    sigma = mat.std(axis=0, keepdims=True)
    sigma = np.where(sigma < 1e-6, 1.0, sigma)
    z = (mat - mu) / sigma
    scores = np.linalg.norm(z, axis=1)
    order = np.argsort(-scores)
    return [int(i) + 1 for i in order[:3]]
