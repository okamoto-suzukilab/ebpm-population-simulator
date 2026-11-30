# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec for macOS build."""

from PyInstaller.utils.hooks import collect_all

datas, binaries, hiddenimports = [], [], []
for pkg in ("fastapi", "uvicorn", "openai", "starlette"):
    d, b, h = collect_all(pkg)
    datas += d
    binaries += b
    hiddenimports += h

# Frontend build artefacts shipped at <bundle>/dist
datas += [("../frontend/dist", "dist")]

# Chatbot knowledge index shipped with the backend bundle.
datas += [("app/services/chatbot/index.json", "app/services/chatbot")]

# Variable premises read at runtime by AI explanations and the chatbot (Issue #139).
datas += [("knowledge", "knowledge")]

# Default dataset loaded when a session has not uploaded its own file (Issue #130).
datas += [("app/data/default_data.xlsx", "app/data")]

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
    console=True,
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

app = BUNDLE(
    coll,
    name="SupportTool.app",
    icon=None,
    bundle_identifier="com.suzukilab.supporttool",
    info_plist={
        "NSHighResolutionCapable": True,
        "CFBundleDisplayName": "人口減少等対策支援ツール",
        "CFBundleShortVersionString": "1.0.0",
    },
)
