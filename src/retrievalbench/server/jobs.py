"""Running a benchmark from the app, in a background thread with visible progress."""

from __future__ import annotations

import re
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from retrievalbench.config import RunConfig
from retrievalbench.log import redact

_STEP = re.compile(r"^\[(\d+)/(\d+)\]\s*(.*)$")


@dataclass
class RunStatus:
    running: bool = False
    done: int = 0
    total: int = 0
    current: str = ""
    run_id: str | None = None
    error: str | None = None
    log: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "running": self.running,
            "done": self.done,
            "total": self.total,
            "current": self.current,
            "run_id": self.run_id,
            "error": self.error,
            "log": self.log[-20:],
        }


class RunJob:
    """At most one run at a time; the status is read by the app every second."""

    def __init__(self, on_finish: Callable[[], None]) -> None:
        self.status = RunStatus()
        self._lock = threading.Lock()
        self._on_finish = on_finish

    def start(self, config: RunConfig, resume: bool) -> bool:
        with self._lock:
            if self.status.running:
                return False
            self.status = RunStatus(running=True, current="Preparing")
        threading.Thread(target=self._work, args=(config, resume), daemon=True).start()
        return True

    def _progress(self, message: str) -> None:
        step = _STEP.match(message)
        if step:
            done, total, label = int(step.group(1)), int(step.group(2)), step.group(3)
            self.status.done = done - 1
            self.status.total = total
            self.status.current = label.replace(": already done", "")
        self.status.log.append(message)

    def _work(self, config: RunConfig, resume: bool) -> None:
        # Imported here: the runner pulls in faiss and, for local models, torch.
        from retrievalbench.runner.run import Runner

        try:
            runner = Runner(config, progress=self._progress)
            self.status.run_id = runner.run(resume=resume)
            self.status.done = self.status.total
            self.status.current = "Finished"
        except Exception as exc:  # shown to the user, who can fix it and try again
            self.status.error = redact(str(exc)) or type(exc).__name__
        finally:
            self.status.running = False
            self._on_finish()
