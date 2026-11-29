"""One open project: its config, its database and the cached numbers shown for it.

The dashboard swaps the whole Workspace when another project is opened or a run
finishes, so no cache can show numbers from a different project or a stale run.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from functools import cached_property, lru_cache
from pathlib import Path
from typing import Any

from retrievalbench.config import ConfigError, RunConfig
from retrievalbench.models import Document, Question
from retrievalbench.report.data import run_overview
from retrievalbench.runner.run import DB_NAME, load_corpus, open_db


class Workspace:
    def __init__(self, config: RunConfig, config_path: Path | None = None) -> None:
        self.config = config
        self.config_path = config_path
        open_db(config).close()  # creates the schema on a fresh workdir
        self.db_path = config.workdir / DB_NAME
        self.overview = lru_cache(maxsize=64)(self._overview)

    @contextmanager
    def db(self) -> Iterator[sqlite3.Connection]:
        # One short-lived connection per request: FastAPI runs sync endpoints in a
        # thread pool, and WAL mode lets these readers run beside a writing run.
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
        finally:
            conn.close()

    @cached_property
    def corpus(self) -> tuple[dict[str, Document], dict[str, Question]]:
        try:
            loaded = load_corpus(self.config.model_copy(update={"split": "all"}))
        except (ConfigError, OSError):
            # The documents or questions may have moved since the run; metrics
            # still display, only question text and highlighting are missing.
            return {}, {}
        return (
            {d.doc_id: d for d in loaded.documents},
            {q.question_id: q for q in loaded.questions},
        )

    def _overview(self, run_id: str, k: int | None) -> dict[str, Any]:
        with self.db() as conn:
            return run_overview(
                conn, run_id, self.config.seed, self.config.bootstrap_resamples, k, self.corpus[1]
            )
