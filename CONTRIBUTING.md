# Contributing

## Setup

```sh
uv sync --all-extras          # Python 3.11 or 3.12; `local` pulls torch for real embeddings
cd web && npm ci && cd ..     # only needed to change the dashboard
uv run pre-commit install     # ruff, mypy and gitleaks before every commit
```

## Checks

```sh
uv run ruff check . && uv run ruff format --check .
uv run mypy
uv run pytest --cov            # fails under 85% coverage
uv run pytest -m ui tests/ui   # dashboard screenshots and axe; needs Chromium or Chrome
```

After changing anything in `web/`, run `npm run build` in `web/` and commit the output in `src/retrievalbench/server/static/`; CI checks that it matches.

## Rules for changes

- Every row of `docs/failure-modes.md` has a test whose name starts with its ID. A change that adds a failure mode adds a row and a test.
- Metric code changes must update `tests/fixtures/golden.json` deliberately: `UPDATE_GOLDEN=1 uv run pytest -k golden`, then explain the change in the commit message.
- Numbers in the README come from a real run with the command and seed printed next to them. Never edit them by hand.
- Commit messages follow Conventional Commits (`feat:`, `fix:`, `test:`, `docs:`).
