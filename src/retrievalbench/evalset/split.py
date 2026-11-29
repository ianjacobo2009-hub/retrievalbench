"""Dev/test split by document (E5).

Splitting by question would put questions about the same paragraph on both sides,
so settings tuned on dev would look better on test than they will on new documents.
The split is a seeded hash of doc_id: stable when questions are added, and the same
on every machine.
"""

from __future__ import annotations

import hashlib

from retrievalbench.models import Question, Split


def document_split(doc_id: str, seed: int, test_fraction: float = 0.5) -> Split:
    digest = hashlib.sha256(f"{seed}:{doc_id}".encode()).digest()
    bucket = int.from_bytes(digest[:8], "big") / 2**64
    return Split.TEST if bucket < test_fraction else Split.DEV


def assign_splits(
    questions: list[Question], seed: int, test_fraction: float = 0.5
) -> list[Question]:
    """A question goes to test only if all of its evidence documents do.

    A question whose evidence spans a dev and a test document would leak dev text
    into test, so it is assigned to dev.
    """
    out = []
    for q in questions:
        splits = {document_split(s.doc_id, seed, test_fraction) for s in q.gold_spans}
        split = Split.TEST if splits == {Split.TEST} else Split.DEV
        out.append(q.model_copy(update={"split": split}))
    return out
