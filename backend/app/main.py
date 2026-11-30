import os
import sys
from contextlib import asynccontextmanager

import anyio
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.api.routes import upload, data
from app.api.routes import overview
from app.api.routes import impact
from app.api.routes import pca
from app.api.routes import twodmap
from app.api.routes import simulation
from app.api.routes import chat
from app.api.routes import summary
from app.api.routes import llmops_admin
from app.analysis_session_middleware import AnalysisSessionMiddleware, is_secure_session_cookie_enabled
from app.services.analysis_session import session_state_store
from app.services.data_processor import preload_default_upload
from app.demo_hosting import configure_demo_access, mount_frontend

def resource_path(rel: str) -> str:

    base = getattr(sys, '_MEIPASS', os.path.dirname(os.path.abspath(__file__)))
    return os.path.join(base, rel)

IS_FROZEN = getattr(sys, 'frozen', False)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    # Uvicorn accepts connections only after this, so no request can see openpyxl half-imported (Issue #173).
    await anyio.to_thread.run_sync(preload_default_upload)
    yield


app = FastAPI(
    title="支援ツール API",
    version="1.0.0",
    description="データ分析・可視化支援ツールのバックエンド API",
    lifespan=lifespan,
)

# Register before CORS: preflight must not create analysis sessions.
app.add_middleware(
    AnalysisSessionMiddleware,
    store=session_state_store,
    is_cookie_secure=is_secure_session_cookie_enabled(),
)

if not IS_FROZEN:
    app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
    )




app.include_router(upload.router, prefix="/api")
app.include_router(data.router, prefix="/api")
app.include_router(overview.router, prefix="/api")
app.include_router(impact.router, prefix="/api")
app.include_router(pca.router, prefix="/api")
app.include_router(twodmap.router, prefix="/api")
app.include_router(simulation.router, prefix="/api")
app.include_router(chat.router, prefix="/api")
app.include_router(summary.router, prefix="/api")
if not configure_demo_access(app):
    app.include_router(llmops_admin.router, prefix="/api")
@app.get("/api/health")
async def health_check():
    return {"status": "healthy"}


DIST_DIR = resource_path('dist')
mount_frontend(app, DIST_DIR)
