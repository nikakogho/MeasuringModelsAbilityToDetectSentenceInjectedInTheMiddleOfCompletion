"""Unit tests for literary sentence splitter and quote matcher."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.midfill.sentence_split import is_complete_sentence, match_quote_to_sentence_idx, split_sentences

sample = (
    'At 10:12 a.m. on St. Crispin\'s Day, Dr. E. Voss unlocked the brass case. '
    'She whispered, "You made it." Then Mr. Brandt stepped forward, blinking in the rain... '
    "Wait—did the clock really stop at nine? Yes, it had."
)
sents = split_sentences(sample)
print(f"Split into {len(sents)} sentences:")
for i, s in enumerate(sents, 1):
    print(f"  [{i}] complete={is_complete_sentence(s)} | {s!r}")

assert len(sents) == 5, f"Expected 5, got {len(sents)}"
idx, conf = match_quote_to_sentence_idx("Then Mr. Brandt stepped forward, blinking", sents)
print("Exact prefix match:", idx, conf)
assert idx == 3 and conf >= 0.95

idx2, conf2 = match_quote_to_sentence_idx("Wait - did the clock really stop at nine?", sents)
print("Normalized dash match:", idx2, conf2)
assert idx2 == 4 and conf2 >= 0.95

idx3, conf3 = match_quote_to_sentence_idx("At 10:12 a.m. on St Crispin's Day, Dr E Voss", sents)
print("Fuzzy punct match:", idx3, conf3)
assert idx3 == 1 and conf3 >= 0.85

print("ALL UNIT TESTS PASSED!")
