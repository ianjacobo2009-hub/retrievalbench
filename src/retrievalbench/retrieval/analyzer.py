"""Text analysis for BM25: lowercasing, optional accent folding and stopwords per language.

The default analyzer of most BM25 libraries splits on spaces and keeps case, so
"Canción" and "cancion" never match and "de" dominates Spanish scores (R4).
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

_TOKEN = re.compile(r"\w+", re.UNICODE)

STOPWORDS: dict[str, frozenset[str]] = {
    "en": frozenset(
        "a an and are as at be but by for from has have he her his i in is it its of on "
        "or she that the their them they this to was were which who will with you".split()
    ),
    "es": frozenset(
        "a al algo como con de del el ella ellos en entre era es esta este esto fue ha "
        "han la las le les lo los más mas me mi muy no nos o para pero por que se si sin "
        "sobre su sus también te tu un una uno y ya".split()
    ),
}


def fold_accents(text: str) -> str:
    decomposed = unicodedata.normalize("NFD", text)
    return "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")


@dataclass(frozen=True)
class Analyzer:
    language: str = "en"
    fold: bool = True
    remove_stopwords: bool = True

    def __call__(self, text: str) -> list[str]:
        text = text.lower()
        if self.fold:
            text = fold_accents(text)
        tokens = _TOKEN.findall(text)
        if self.remove_stopwords:
            stop = STOPWORDS.get(self.language, frozenset())
            if self.fold:
                stop = frozenset(fold_accents(w) for w in stop)
            tokens = [t for t in tokens if t not in stop]
        return tokens
