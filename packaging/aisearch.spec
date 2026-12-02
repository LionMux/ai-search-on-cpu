# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec building portable dist/AISearchCPU/ with AISearchCPU.exe and aisearch-cli.exe."""

from pathlib import Path
from PyInstaller.utils.hooks import collect_all, collect_submodules

PROJECT_ROOT = Path(SPECPATH).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"

datas = [
    (str(SRC_DIR / "aisearch" / "ui" / "static"), "aisearch/ui/static"),
]
binaries = []
hiddenimports = []

for pkg in (
    "sqlite_vec",
    "rapidocr",
    "onnxruntime",
    "webview",
    "clr_loader",
    "pythonnet",
    "pymupdf",
    "snowballstemmer",
):
    pkg_datas, pkg_bins, pkg_hidden = collect_all(pkg)
    datas += pkg_datas
    binaries += pkg_bins
    hiddenimports += pkg_hidden

for mod in (
    "aisearch",
    "uvicorn",
    "fastapi",
    "starlette",
    "pydantic",
    "httpx",
    "loguru",
    "win32_setctime",
    "colorama",
    "fastembed",
    "markdown_it",
    "mdurl",
):
    hiddenimports += collect_submodules(mod)

excludes = [
    "torch",
    "torchvision",
    "torchaudio",
    "tensorflow",
    "matplotlib",
    "scipy",
    "pytest",
    "mypy",
    "ruff",
    "IPython",
    "jupyter",
]

a_desktop = Analysis(
    [str(PROJECT_ROOT / "packaging" / "desktop_entry.py")],
    pathex=[str(SRC_DIR)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
    optimize=0,
)
pyz_desktop = PYZ(a_desktop.pure)

exe_desktop = EXE(
    pyz_desktop,
    a_desktop.scripts,
    [],
    exclude_binaries=True,
    name="AISearchCPU",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)

a_cli = Analysis(
    [str(PROJECT_ROOT / "packaging" / "cli_entry.py")],
    pathex=[str(SRC_DIR)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
    optimize=0,
)
pyz_cli = PYZ(a_cli.pure)

exe_cli = EXE(
    pyz_cli,
    a_cli.scripts,
    [],
    exclude_binaries=True,
    name="aisearch-cli",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=True,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)

coll = COLLECT(
    exe_desktop,
    a_desktop.binaries,
    a_desktop.datas,
    exe_cli,
    a_cli.binaries,
    a_cli.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="AISearchCPU",
)
