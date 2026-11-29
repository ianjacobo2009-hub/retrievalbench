"""Tiny stopword-based language guess for English and Spanish.

It only has to be good enough to warn when an English-only embedding model is
pointed at Spanish documents (M7) and to pick a BM25 stopword list (R4), so a
dependency-free heuristic is preferred over a full language-ID model.
"""

from __future__ import annotations

import re

_WORD = re.compile(r"[^\W\d_]+", re.UNICODE)

# Function words that are frequent in one language and rare in the other.
_EN = frozenset(
    "the and of to is in that it was for with as on are be this by not or have from at "
    "which but they you were his her an".split()
)
_ES = frozenset(
    "el la los las de que y en un una es por con para no se su al lo como más pero sus le "
    "ya o fue este ha muy también del".split()
)

# Below this many function-word hits the text is too short or too unusual to call.
_MIN_EVIDENCE = 5


def detect_language(text: str, sample_chars: int = 20_000) -> str:
    """Return "en", "es" or "unknown"."""
    words = [w.lower() for w in _WORD.findall(text[:sample_chars])]
    en = sum(w in _EN for w in words)
    es = sum(w in _ES for w in words)
    if max(en, es) < _MIN_EVIDENCE:
        return "unknown"
    # Require a clear margin; mixed-language documents stay "unknown".
    if en >= 2 * es:
        return "en"
    if es >= 2 * en:
        return "es"
    return "unknown"
