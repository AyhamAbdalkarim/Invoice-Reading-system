"""
FastAPI application factory — the main entry point for the Invoice Read System.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from app import __version__
from app.api.routes import router
from app.config import settings
from app.utils.logger import logger

# Paths for the web interface
_APP_DIR = Path(__file__).resolve().parent
_STATIC_DIR = _APP_DIR / "static"
_TEMPLATE_DIR = _APP_DIR / "templates"


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application startup / shutdown hooks."""
    logger.info(f"Invoice Read System v{__version__} starting up")
    logger.info(f"Upload dir  : {settings.UPLOAD_DIR}")
    logger.info(f"Results dir : {settings.RESULTS_DIR}")
    logger.info(f"Ollama AI   : {'enabled' if settings.OLLAMA_ENABLED else 'disabled'} (model: {settings.OLLAMA_MODEL})")
    settings.ensure_dirs()
    yield
    logger.info("Invoice Read System shutting down")


def create_app() -> FastAPI:
    """Build and configure the FastAPI application."""
    app = FastAPI(
        title="Invoice Read System",
        description=(
            "Production-ready API for extracting structured data from "
            "invoice images and PDFs using OCR, NLP, and pattern recognition."
        ),
        version=__version__,
        lifespan=lifespan,
        docs_url="/docs",
        redoc_url="/redoc",
    )

    # CORS — allow all origins for development; restrict in production
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Serve static files (CSS, JS)
    app.mount("/static", StaticFiles(directory=str(_STATIC_DIR)), name="static")

    # Register API routes
    app.include_router(router, prefix="/api/v1", tags=["Invoice Extraction"])

    # ── Web interface ───────────────────────────────────────────────
    _index_html = (_TEMPLATE_DIR / "index.html").read_text(encoding="utf-8")

    @app.get("/", response_class=HTMLResponse)
    async def web_interface():
        """Serve the main web interface."""
        return HTMLResponse(content=_index_html)

    # Global exception handler
    @app.exception_handler(Exception)
    async def global_exception_handler(request, exc):
        logger.error(f"Unhandled error: {exc}", exc_info=True)
        return JSONResponse(
            status_code=500,
            content={
                "status": "error",
                "message": "An internal error occurred. Please check the logs.",
            },
        )

    return app


app = create_app()

