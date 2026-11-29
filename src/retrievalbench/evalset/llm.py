"""LLM access for question generation: one small interface, a Claude client, a
response cache and a hard spending cap.

Nothing here runs unless `evalset build` is called with a provider, and the Claude
client needs credentials from the environment (O2): keys are never read from the
config file or written anywhere.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from dataclasses import dataclass
from typing import Any, Literal, Protocol

from retrievalbench.embedding.backends import SetupError
from retrievalbench.store.db import transaction

# USD per million tokens (input, output). Thinking tokens bill as output.
PRICES: dict[str, tuple[float, float]] = {
    "claude-opus-5-5": (4.00, 20.00),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-haiku-5-5": (0.10, 0.50),
}
DEFAULT_MODEL = "claude-opus-5-5"
Effort = Literal["low", "medium", "high", "xhigh", "max"]
# Per-call ceiling on generated tokens (thinking included); it bounds the worst
# case the budget check has to assume for every call.
MAX_OUTPUT_TOKENS = 4000

CACHE_SCHEMA = """
CREATE TABLE IF NOT EXISTS llm_cache (
    key TEXT PRIMARY KEY,
    text TEXT NOT NULL,
    input_tokens INTEGER NOT NULL,
    output_tokens INTEGER NOT NULL
);
"""


class BudgetExhaustedError(RuntimeError):
    pass


class RefusedError(RuntimeError):
    """The model declined the request; the candidate is discarded, not retried."""


@dataclass(frozen=True)
class Reply:
    text: str
    input_tokens: int
    output_tokens: int
    cached: bool = False


class LLM(Protocol):
    model: str

    def complete(self, system: str, user: str, schema: dict[str, Any]) -> Reply: ...


class ClaudeLLM:
    """Claude through the official SDK, with JSON-schema structured output.

    Effort defaults to "low": writing one question about one paragraph is a simple
    task, and effort is the main lever on cost per question. Server-side fallback
    is enabled so a policy decline on the main model is retried on another one
    inside the same call instead of losing the candidate.
    """

    def __init__(self, model: str = DEFAULT_MODEL, effort: Effort = "low") -> None:
        try:
            import anthropic
        except ImportError as exc:
            raise SetupError(
                "question generation needs the optional LLM dependency; run `uv sync --extra llm`"
            ) from exc
        if model not in PRICES:
            known = ", ".join(sorted(PRICES))
            raise SetupError(f"no price known for {model!r}; supported: {known}")
        self.model = model
        self._effort = effort
        # Credentials resolve from the environment (ANTHROPIC_API_KEY or an
        # `ant auth login` profile); the SDK retries 429 and 5xx with backoff (M5).
        self._client = anthropic.Anthropic(max_retries=4)

    def complete(self, system: str, user: str, schema: dict[str, Any]) -> Reply:
        from anthropic.types.beta import BetaMessageParam, BetaOutputConfigParam

        messages: list[BetaMessageParam] = [{"role": "user", "content": user}]
        output_config: BetaOutputConfigParam = {
            "effort": self._effort,
            "format": {"type": "json_schema", "schema": schema},
        }
        response = self._client.beta.messages.create(
            model=self.model,
            max_tokens=MAX_OUTPUT_TOKENS,
            system=system,
            messages=messages,
            output_config=output_config,
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
        )
        if response.stop_reason == "refusal":
            raise RefusedError("the model declined to write a question for this passage")
        text = next((b.text for b in response.content if b.type == "text"), "")
        return Reply(text, response.usage.input_tokens, response.usage.output_tokens)


class Spending:
    """Tracks spend and refuses any call that could push it past the budget (O1).

    The check assumes the worst case for the next call (full input plus the
    maximum output), so the cap holds even if every remaining reply is long.
    """

    def __init__(self, model: str, budget_usd: float) -> None:
        self.price_in, self.price_out = PRICES.get(model, (0.0, 0.0))
        self.budget_usd = budget_usd
        self.spent_usd = 0.0
        self.calls = 0

    def cost(self, input_tokens: int, output_tokens: int) -> float:
        return (input_tokens * self.price_in + output_tokens * self.price_out) / 1_000_000

    def worst_case(self, prompt_chars: int) -> float:
        # Claude's tokenizer averages ~4 characters per token for English prose;
        # 2.5 is used so Spanish and code-heavy passages stay under the estimate.
        return self.cost(int(prompt_chars / 2.5) + 50, MAX_OUTPUT_TOKENS)

    def check(self, prompt_chars: int) -> None:
        if self.spent_usd + self.worst_case(prompt_chars) > self.budget_usd:
            raise BudgetExhaustedError(
                f"stopping at ${self.spent_usd:.4f} spent: the next call could exceed the "
                f"${self.budget_usd:.2f} budget"
            )

    def record(self, reply: Reply) -> None:
        self.calls += 1
        if not reply.cached:
            self.spent_usd += self.cost(reply.input_tokens, reply.output_tokens)


class CachedLLM:
    """Replays identical requests from SQLite, so a rerun or a resumed build costs
    nothing for the questions it already generated. Only cache misses are checked
    against the budget and counted as spend."""

    def __init__(self, inner: LLM, conn: sqlite3.Connection, spending: Spending) -> None:
        self.inner = inner
        self.model = inner.model
        self.spending = spending
        self._conn = conn
        conn.executescript(CACHE_SCHEMA)

    def _key(self, system: str, user: str, schema: dict[str, Any]) -> str:
        payload = json.dumps([self.model, system, user, schema], sort_keys=True)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def complete(self, system: str, user: str, schema: dict[str, Any]) -> Reply:
        key = self._key(system, user, schema)
        row = self._conn.execute(
            "SELECT text, input_tokens, output_tokens FROM llm_cache WHERE key=?", (key,)
        ).fetchone()
        if row:
            cached = Reply(row["text"], row["input_tokens"], row["output_tokens"], cached=True)
            self.spending.record(cached)
            return cached
        self.spending.check(len(system) + len(user) + len(json.dumps(schema)))
        reply = self.inner.complete(system, user, schema)
        self.spending.record(reply)
        with transaction(self._conn):
            self._conn.execute(
                "INSERT OR REPLACE INTO llm_cache VALUES (?, ?, ?, ?)",
                (key, reply.text, reply.input_tokens, reply.output_tokens),
            )
        return reply


def parse_provider(spec: str) -> tuple[str, str]:
    """`anthropic:claude-opus-5-5` -> ("anthropic", "claude-opus-5-5")."""
    provider, _, model = spec.partition(":")
    if provider != "anthropic" or not model:
        raise ValueError(f"--llm must look like anthropic:<model>, got {spec!r}")
    return provider, model
