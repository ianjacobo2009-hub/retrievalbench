"""Checks on the repository itself: locked dependencies and CI that uses them."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).parents[2]


def test_O12_lockfiles_are_committed_and_ci_installs_from_them() -> None:
    assert (ROOT / "uv.lock").is_file()
    assert (ROOT / "web" / "package-lock.json").is_file()
    ci = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    assert "uv sync --locked" in ci
    assert "npm ci" in ci
    assert "npm install" not in ci
    dependabot = (ROOT / ".github" / "dependabot.yml").read_text(encoding="utf-8")
    for ecosystem in ("uv", "npm", "github-actions"):
        assert f"package-ecosystem: {ecosystem}" in dependabot


def test_O2_secrets_stay_out_of_the_repository() -> None:
    ignored = (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
    assert ".env" in ignored
    example = (ROOT / ".env.example").read_text(encoding="utf-8")
    for line in example.splitlines():
        if "=" in line and not line.startswith("#"):
            assert line.split("=", 1)[1] == "", line  # names only, never values
    hooks = (ROOT / ".pre-commit-config.yaml").read_text(encoding="utf-8")
    assert "gitleaks" in hooks
