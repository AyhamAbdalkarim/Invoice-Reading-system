"""
Application configuration — environment-driven with sensible defaults.
"""

import os
from pathlib import Path
from pydantic_settings import BaseSettings


BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Central configuration loaded from environment / .env file."""

    # ── Paths ───────────────────────────────────────────────────────────
    UPLOAD_DIR: Path = BASE_DIR / "uploads"
    RESULTS_DIR: Path = BASE_DIR / "results"
    LOG_DIR: Path = BASE_DIR / "logs"
    TEMPLATE_DIR: Path = BASE_DIR / "templates"
    CORRECTION_DIR: Path = BASE_DIR / "corrections"
    DATABASE_PATH: Path = BASE_DIR / "invoice_system.db"

    # ── OCR ─────────────────────────────────────────────────────────────
    TESSERACT_CMD: str = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
    TESSERACT_LANG: str = "eng"  # add more with + e.g. "eng+ara+fra+deu+spa"
    OCR_DPI: int = 300
    OCR_PSM: int = 3  # page segmentation mode (3 = fully auto)

    # ── Preprocessing ───────────────────────────────────────────────────
    DESKEW_ENABLED: bool = True
    DENOISE_ENABLED: bool = True
    THRESHOLD_ENABLED: bool = True
    RESIZE_ENABLED: bool = True
    TARGET_WIDTH: int = 2480  # A4 at 300 DPI

    # ── Extraction ──────────────────────────────────────────────────────
    CONFIDENCE_THRESHOLD: float = 0.60  # below this → flag for review
    MIN_LINE_ITEM_CONFIDENCE: float = 0.50

    # ── API ─────────────────────────────────────────────────────────────
    API_HOST: str = "0.0.0.0"
    API_PORT: int = 8000
    MAX_UPLOAD_SIZE_MB: int = 50
    ALLOWED_EXTENSIONS: str = ".jpg,.jpeg,.png,.pdf,.tiff,.bmp"

    # ── Ollama AI Vision (open-source, local) ────────────────────────────
    OLLAMA_BASE_URL: str = "http://localhost:11434"
    OLLAMA_MODEL: str = "qwen2.5:3b"  # Fast text model for structuring OCR text
    OLLAMA_ENABLED: bool = True
    OLLAMA_TIMEOUT: int = 600  # seconds — CPU inference can be slow on first run

    # ── LLM (optional — set key to enable) ──────────────────────────────
    OPENAI_API_KEY: str = ""
    LLM_MODEL: str = "gpt-4o-mini"
    LLM_ENABLED: bool = False

    # ── Logging ─────────────────────────────────────────────────────────
    LOG_LEVEL: str = "INFO"

    class Config:
        env_file = str(BASE_DIR / ".env")
        env_file_encoding = "utf-8"

    # ── Helpers ──────────────────────────────────────────────────────────
    @property
    def allowed_extensions_set(self) -> set[str]:
        return {e.strip().lower() for e in self.ALLOWED_EXTENSIONS.split(",")}

    def ensure_dirs(self) -> None:
        """Create required directories if they don't exist."""
        for d in (self.UPLOAD_DIR, self.RESULTS_DIR, self.LOG_DIR, self.TEMPLATE_DIR, self.CORRECTION_DIR):
            d.mkdir(parents=True, exist_ok=True)


settings = Settings()
settings.ensure_dirs()

