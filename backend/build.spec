# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec for the SupportTool backend.

PyInstaller ships built-in hooks for pandas / numpy / scipy / scikit-learn /
statsmodels, so we do NOT call collect_all() on those.  Doing so transitively
drags in PyQt5 / matplotlib backends and stalls analysis for hours.

We DO collect_all() for fastapi / uvicorn / openai because their dynamic
imports (lifespan loops, response classes, transport adapters) are not all
discovered statically.
"""
import os
from PyInstaller.utils.hooks import collect_all

datas, binaries, hiddenimports = [], [], []
for pkg in ("fastapi", "uvicorn", "openai", "starlette"):
    d, b, h = collect_all(pkg)
    datas += d
    binaries += b
    hiddenimports += h

# Anaconda の標準ライブラリ拡張モジュール (_ctypes, _bz2 等) が依存している
# DLL は C:\anaconda3\Library\bin にあるが PyInstaller の自動検出が拾えないので
# ここで明示的に同梱する。
_ANACONDA_BIN = r"C:\anaconda3\Library\bin"
_EXTRA_DLLS = [
    "ffi.dll",         # _ctypes
    "libbz2.dll",      # _bz2
    "liblzma.dll",     # _lzma
    "libexpat.dll",    # pyexpat
    "sqlite3.dll",     # _sqlite3
    "libmpdec-4.dll",  # _decimal
    "libssl-3-x64.dll",     # _ssl (uvicorn / openai が import)
    "libcrypto-3-x64.dll",  # _ssl, _hashlib
]
for _dll in _EXTRA_DLLS:
    _path = os.path.join(_ANACONDA_BIN, _dll)
    if os.path.exists(_path):
        binaries.append((_path, "."))

# Frontend build artefacts shipped at <bundle>/dist
datas += [("../frontend/dist", "dist")]

datas += [("app/services/chatbot/index.json", "app/services/chatbot")]

# Variable premises read at runtime by AI explanations and the chatbot (Issue #139).
datas += [("knowledge", "knowledge")]

# Default dataset loaded when a session has not uploaded its own file (Issue #130).
datas += [("app/data/default_data.xlsx", "app/data")]

# Extra hidden imports that the built-in hooks miss for our usage
hiddenimports += [
    "uvicorn.logging",
    "uvicorn.loops.auto",
    "uvicorn.protocols.http.auto",
    "uvicorn.protocols.websockets.auto",
    "uvicorn.lifespan.on",
    "email_validator",
    "openpyxl",
    "sklearn.utils._typedefs",
    "sklearn.utils._heap",
    "sklearn.utils._sorting",
    "sklearn.utils._vector_sentinel",
    "sklearn.neighbors._partition_nodes",
]

# Heavy / GUI / ML toolkits we never import — exclude so PyInstaller does not
# walk them when another package conditionally references them.
excludes = [
    "psycopg", "psycopg_pool", "psycopg_binary",
    "matplotlib",
    "PyQt5", "PyQt6", "PySide2", "PySide6",
    "tkinter",
    "tensorflow", "torch", "jax",
    "IPython", "jupyter", "notebook", "ipykernel",
    "nltk", "spacy",
    "sphinx", "pytest",
]

a = Analysis(
    ["run.py"],
    pathex=[],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    exclude_binaries=True,
    name="SupportTool",
    debug=False,
    strip=False,
    upx=False,
    console=True,  # 初回は True (エラー確認用)。安定したら False に
    disable_windowed_traceback=False,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    name="SupportTool",
)
