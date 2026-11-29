# PyInstaller spec for the desktop app. Build with:
#   uv sync --all-extras && uv run python packaging/prepare.py
#   uv run pyinstaller packaging/RetrievalBench.spec --noconfirm
import sys
from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files, collect_submodules

ROOT = Path(SPECPATH).parent
ASSETS = Path(SPECPATH) / "build-assets"
PKG = ROOT / "src" / "retrievalbench"

datas = [
    (str(PKG / "server" / "static"), "retrievalbench/server/static"),
    (str(PKG / "report" / "fonts"), "retrievalbench/report/fonts"),
    (str(PKG / "report" / "theme.css"), "retrievalbench/report"),
    (str(ROOT / "examples" / "corpus"), "examples/corpus"),
    (str(ROOT / "examples" / "evalset"), "examples/evalset"),
    (str(ROOT / "examples" / "DATA-ATTRIBUTION.md"), "examples"),
    (str(ASSETS / "tiktoken_cache"), "tiktoken_cache"),
]
datas += collect_data_files("transformers", include_py_files=False)
datas += collect_data_files("sentence_transformers")

hiddenimports = (
    collect_submodules("retrievalbench")
    + collect_submodules("uvicorn")
    + collect_submodules("tiktoken_ext")
    + ["rank_bm25", "faiss", "sentence_transformers"]
)

a = Analysis(
    [str(Path(SPECPATH) / "launch.py")],
    pathex=[str(ROOT / "src")],
    datas=datas,
    hiddenimports=hiddenimports,
    excludes=["tkinter", "matplotlib", "IPython", "pytest", "playwright", "torch.utils.tensorboard"],
    noarchive=False,
)
pyz = PYZ(a.pure)
icon = str(ASSETS / ("icon.icns" if sys.platform == "darwin" else "icon.ico"))
exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="RetrievalBench",
    console=False,
    icon=icon,
)
coll = COLLECT(exe, a.binaries, a.datas, name="RetrievalBench")
if sys.platform == "darwin":
    app = BUNDLE(
        coll,
        name="RetrievalBench.app",
        icon=icon,
        bundle_identifier="io.github.ianjacobo2009-hub.retrievalbench",
        info_plist={
            "CFBundleShortVersionString": "0.1.0",
            "NSHighResolutionCapable": True,
            "LSMinimumSystemVersion": "12.0",
        },
    )
