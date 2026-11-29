"""Entry point of the packaged desktop app (PyInstaller)."""

import os
import sys
from pathlib import Path

if getattr(sys, "frozen", False):
    bundle = Path(getattr(sys, "_MEIPASS", Path(sys.executable).parent))
    # The tokenizer table ships inside the app, so nothing is downloaded on first use.
    os.environ.setdefault("TIKTOKEN_CACHE_DIR", str(bundle / "tiktoken_cache"))

from retrievalbench.desktop import main

if __name__ == "__main__":
    main()
