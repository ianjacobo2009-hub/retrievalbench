"""Environment checks behind `retrievalbench doctor` (M4, M6, O13)."""

from __future__ import annotations

import os
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from retrievalbench.embedding.registry import REGISTRY, ModelSpec
from retrievalbench.runner.manifest import package_versions

Status = Literal["ok", "warn", "fail"]

# Peak memory target for a 50k-chunk corpus; below this a laptop will likely swap.
RECOMMENDED_MEMORY_GB = 4.0
LOW_DISK_GB = 2.0
KEY_VARIABLES = ("OPENAI_API_KEY", "ANTHROPIC_API_KEY")


@dataclass(frozen=True)
class Check:
    name: str
    status: Status
    detail: str


def total_memory_gb() -> float | None:
    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        page_size = os.sysconf("SC_PAGE_SIZE")
    except (AttributeError, ValueError, OSError):
        return None
    return float(pages * page_size / 1e9)


def model_is_cached(spec: ModelSpec) -> bool:
    if spec.provider != "local":
        return True
    try:
        from huggingface_hub import try_to_load_from_cache
    except ImportError:
        return False
    found = try_to_load_from_cache(spec.model_id, "config.json", revision=spec.revision)
    return isinstance(found, str)


def download_model(spec: ModelSpec) -> None:
    from huggingface_hub import snapshot_download

    snapshot_download(spec.model_id, revision=spec.revision)


def directory_size(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def run_checks(workdir: Path) -> list[Check]:
    checks: list[Check] = []
    py = sys.version_info
    checks.append(
        Check(
            "python",
            "ok" if py >= (3, 11) else "fail",
            f"{py.major}.{py.minor}.{py.micro}" + ("" if py >= (3, 11) else " (3.11+ required)"),
        )
    )
    versions = package_versions()
    checks.append(
        Check("packages", "ok", ", ".join(f"{k} {v}" for k, v in sorted(versions.items())))
    )
    has_local = "sentence-transformers" in versions
    for spec in REGISTRY.values():
        if spec.provider != "local":
            continue
        if not has_local:
            checks.append(
                Check(f"model {spec.name}", "warn", "local extras missing: `uv sync --extra local`")
            )
        elif model_is_cached(spec):
            checks.append(
                Check(f"model {spec.name}", "ok", f"cached at revision {spec.revision[:8]}")
            )
        else:
            checks.append(
                Check(
                    f"model {spec.name}",
                    "warn",
                    "not downloaded; `retrievalbench doctor --download` fetches it",
                )
            )
    for var in KEY_VARIABLES:
        # Presence only. The value is never read into output.
        state = "set" if os.environ.get(var) else "not set (only needed for paid APIs)"
        checks.append(Check(f"key {var}", "ok", state))
    target = workdir if workdir.exists() else workdir.parent
    free_gb = shutil.disk_usage(target if target.exists() else Path.cwd()).free / 1e9
    checks.append(
        Check("disk", "ok" if free_gb >= LOW_DISK_GB else "warn", f"{free_gb:.1f} GB free")
    )
    memory = total_memory_gb()
    if memory is None:
        checks.append(Check("memory", "warn", "could not read total memory"))
    else:
        status: Status = "ok" if memory >= RECOMMENDED_MEMORY_GB else "warn"
        checks.append(Check("memory", status, f"{memory:.1f} GB total"))
    cache_mb = directory_size(workdir) / 1e6
    checks.append(
        Check(
            "cache", "ok", f"{cache_mb:.1f} MB in {workdir} (`retrievalbench cache clean` frees it)"
        )
    )
    return checks
