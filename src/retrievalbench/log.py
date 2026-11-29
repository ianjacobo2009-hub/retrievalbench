"""Logging that cannot print credentials (O2).

Redaction runs on the final formatted message, so a key that reaches a log line
through an exception message or an f-string is still masked.
"""

from __future__ import annotations

import logging
import os
import re

# Shapes of common API keys and auth headers. Deliberately broad: a false positive
# costs a masked word in a log line, a false negative leaks a key.
_KEY_PATTERNS = (
    re.compile(r"sk-[A-Za-z0-9_\-]{16,}"),
    re.compile(r"(?i)bearer\s+[A-Za-z0-9._\-]{16,}"),
    re.compile(r"(?i)(api[_-]?key|token|secret|password)(\s*[=:]\s*)(\S+)"),
    re.compile(r"\b(?:pa|hf|gh[pousr])_[A-Za-z0-9]{20,}\b"),
)
SECRET_ENV_SUFFIXES = ("_KEY", "_TOKEN", "_SECRET", "_PASSWORD")
REDACTED = "[redacted]"


def secret_env_values() -> list[str]:
    return [
        value
        for name, value in os.environ.items()
        if name.upper().endswith(SECRET_ENV_SUFFIXES) and len(value) >= 8
    ]


def redact(text: str) -> str:
    for value in secret_env_values():
        text = text.replace(value, REDACTED)
    for pattern in _KEY_PATTERNS:
        if pattern.groups == 3:
            text = pattern.sub(lambda m: f"{m.group(1)}{m.group(2)}{REDACTED}", text)
        else:
            text = pattern.sub(REDACTED, text)
    return text


def contains_secret(text: str) -> bool:
    return redact(text) != text


class RedactingFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        return redact(super().format(record))


def configure(level: str = "INFO") -> logging.Logger:
    logger = logging.getLogger("retrievalbench")
    logger.setLevel(level.upper())
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(RedactingFormatter("%(levelname)s %(name)s: %(message)s"))
        logger.addHandler(handler)
    return logger


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(f"retrievalbench.{name}")
