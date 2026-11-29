"""Gather the files the app bundles: the tokenizer table and the app icons.

Run before PyInstaller: `uv run python packaging/prepare.py`.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw

HERE = Path(__file__).parent
BUILD = HERE / "build-assets"
CL100K_URL = "https://openaipublic.blob.core.windows.net/encodings/cl100k_base.tiktoken"
CL100K_SHA256 = "223921b76ee99bde995b7ff738513eef100fb51d18c93597a113bcffe865b2a7"


def tokenizer_table() -> None:
    import tiktoken

    tiktoken.get_encoding("cl100k_base")  # downloads into the cache if missing
    default_cache = Path(tempfile.gettempdir()) / "data-gym-cache"
    cache = Path(os.environ.get("TIKTOKEN_CACHE_DIR") or default_cache)
    name = hashlib.sha1(CL100K_URL.encode()).hexdigest()
    data = (cache / name).read_bytes()
    if hashlib.sha256(data).hexdigest() != CL100K_SHA256:
        raise SystemExit("cl100k_base table does not match its published hash")
    target = BUILD / "tiktoken_cache"
    target.mkdir(parents=True, exist_ok=True)
    (target / name).write_bytes(data)


def icon(size: int) -> Image.Image:
    """Three bars on the accent colour, the same mark as the favicon."""
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    radius = size // 5
    draw.rounded_rectangle((0, 0, size - 1, size - 1), radius=radius, fill=(31, 78, 121, 255))
    width = max(2, size // 9)
    for x, top in ((0.27, 0.36), (0.5, 0.2), (0.73, 0.48)):
        cx = int(size * x)
        draw.rounded_rectangle(
            (cx - width // 2, int(size * top), cx + width // 2, int(size * 0.76)),
            radius=width // 2,
            fill=(255, 255, 255, 255),
        )
    return img


def icons() -> None:
    BUILD.mkdir(parents=True, exist_ok=True)
    base = icon(1024)
    base.save(BUILD / "icon.png")
    ico_sizes = [(px, px) for px in (16, 32, 48, 64, 128, 256)]
    base.save(BUILD / "icon.ico", sizes=ico_sizes)
    if sys.platform == "darwin":
        iconset = BUILD / "icon.iconset"
        shutil.rmtree(iconset, ignore_errors=True)
        iconset.mkdir()
        for px in (16, 32, 128, 256, 512):
            icon(px).save(iconset / f"icon_{px}x{px}.png")
            icon(px * 2).save(iconset / f"icon_{px}x{px}@2x.png")
        icns = BUILD / "icon.icns"
        subprocess.run(["iconutil", "-c", "icns", str(iconset), "-o", str(icns)], check=True)


if __name__ == "__main__":
    tokenizer_table()
    icons()
    print(f"assets ready in {BUILD}")
