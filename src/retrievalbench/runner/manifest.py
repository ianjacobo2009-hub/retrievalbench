"""The run manifest: everything needed to reproduce a run's numbers (O3).

The manifest is checked for anything that looks like a credential before it is
stored or written; if one is found the run stops instead of saving it (O2).
"""

from __future__ import annotations

import json
import platform
import subprocess
import sys
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from typing import Any

import retrievalbench
from retrievalbench.config import RunConfig
from retrievalbench.embedding.registry import get_spec
from retrievalbench.log import contains_secret

TRACKED_PACKAGES = (
    "numpy",
    "pydantic",
    "tiktoken",
    "faiss-cpu",
    "rank-bm25",
    "sentence-transformers",
    "transformers",
    "torch",
)


class SecretInManifestError(RuntimeError):
    pass


def git_sha(path: Path) -> str | None:
    try:
        out = subprocess.run(
            ["git", "-C", str(path), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() or None


def package_versions() -> dict[str, str]:
    versions = {}
    for name in TRACKED_PACKAGES:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            continue
    return versions


def build_manifest(config: RunConfig, corpus_hash: str, evalset_hash: str) -> dict[str, Any]:
    models = sorted({r.embedder for r in config.retrievers if r.embedder})
    manifest: dict[str, Any] = {
        "retrievalbench_version": retrievalbench.__version__,
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_sha": git_sha(Path(retrievalbench.__file__).parent),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "packages": package_versions(),
        "config_hash": config.config_hash(),
        "seed": config.seed,
        "corpus_hash": corpus_hash,
        "evalset_hash": evalset_hash,
        "models": {
            name: {"model_id": get_spec(name).model_id, "revision": get_spec(name).revision}
            for name in models
        },
        "rerankers": sorted({r.rerank for r in config.retrievers if r.rerank}),
    }
    assert_no_secrets(manifest)
    return manifest


def assert_no_secrets(manifest: dict[str, Any]) -> None:
    if contains_secret(json.dumps(manifest)):
        raise SecretInManifestError(
            "the run manifest contains something that looks like a credential; it was not "
            "saved. Keys belong in environment variables, never in the config file."
        )
