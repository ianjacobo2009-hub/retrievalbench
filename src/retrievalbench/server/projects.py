"""Opening projects, setting up the demo, and remembering the last project.

A project is a folder with a config.yaml (what `retrievalbench init` writes).
The app stores only the path of the last project it opened, in the user's
application-data folder; results stay inside each project's own workdir.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path

from retrievalbench.config import ConfigError, RunConfig, load_config
from retrievalbench.store.db import atomic_write_text

APP_NAME = "RetrievalBench"
CONFIG_NAMES = ("config.yaml", "config.yml", "retrievalbench.yaml")


def data_dir() -> Path:
    if sys.platform == "darwin":
        base = Path.home() / "Library" / "Application Support"
    elif sys.platform == "win32":
        base = Path(os.environ.get("APPDATA", Path.home() / "AppData" / "Roaming"))
    else:
        base = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share"))
    return base / APP_NAME


def find_config(path: Path) -> Path:
    """A config file, or a folder that contains one (directly or in configs/)."""
    path = path.expanduser()
    if path.is_file():
        return path
    if path.is_dir():
        for folder in (path, path / "configs", path / "examples" / "configs"):
            for name in (*CONFIG_NAMES, "demo.yaml"):
                if (folder / name).is_file():
                    return folder / name
    raise ConfigError(
        f"No RetrievalBench project in {path}. A project folder has a config.yaml; "
        "create one with `retrievalbench init`, or try the demo."
    )


def open_project(path: Path) -> tuple[RunConfig, Path]:
    config_path = find_config(path)
    return load_config(config_path), config_path


def demo_source() -> Path | None:
    """The demo corpus that ships with the app or sits in a source checkout."""
    roots = []
    if getattr(sys, "frozen", False):
        roots.append(Path(getattr(sys, "_MEIPASS", Path(sys.executable).parent)) / "examples")
    roots.append(Path(__file__).resolve().parents[3] / "examples")
    for root in roots:
        if (root / "corpus").is_dir() and (root / "evalset").is_dir():
            return root
    return None


DEMO_CONFIG = """\
# Demo: 16 Wikipedia articles and 2,428 SQuAD v1.1 questions (CC BY-SA 4.0).
corpus: corpus
evalset: evalset/squad-demo.jsonl
workdir: .retrievalbench
seed: 13
split: test
top_k: [1, 3, 5, 10]
chunkers:
  - {kind: fixed_tokens, size: 128, overlap: 16}
  - {kind: fixed_tokens, size: 256, overlap: 32}
  - {kind: sentence, max_tokens: 128}
  - {kind: recursive, size: 256}
retrievers:
  - {kind: bm25}
  - {kind: dense, embedder: minilm}
  - {kind: dense, embedder: bge-small-en}
  - {kind: dense, embedder: multilingual-e5-small}
  - {kind: hybrid, embedder: bge-small-en}
"""


def setup_demo(target: Path | None = None) -> Path:
    """Copy the demo into the app's data folder (once) and return its config path."""
    source = demo_source()
    if source is None:
        raise ConfigError("The demo files are not included in this installation.")
    target = target or data_dir() / "demo"
    if not (target / "corpus").is_dir():
        target.mkdir(parents=True, exist_ok=True)
        shutil.copytree(source / "corpus", target / "corpus", dirs_exist_ok=True)
        shutil.copytree(source / "evalset", target / "evalset", dirs_exist_ok=True)
        attribution = source / "DATA-ATTRIBUTION.md"
        if attribution.is_file():
            shutil.copy2(attribution, target / "DATA-ATTRIBUTION.md")
    config_path = target / "config.yaml"
    if not config_path.is_file():
        atomic_write_text(config_path, DEMO_CONFIG)
    return config_path


def settings_path() -> Path:
    return data_dir() / "settings.json"


def remember_project(config_path: Path, settings: Path | None = None) -> None:
    settings = settings or settings_path()
    atomic_write_text(settings, json.dumps({"last_project": str(config_path)}))


def last_project(settings: Path | None = None) -> Path | None:
    settings = settings or settings_path()
    try:
        value = json.loads(settings.read_text(encoding="utf-8")).get("last_project")
    except (OSError, ValueError):
        return None
    path = Path(value) if isinstance(value, str) else None
    return path if path and path.is_file() else None
