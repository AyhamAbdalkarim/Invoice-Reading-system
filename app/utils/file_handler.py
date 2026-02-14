"""
File upload validation and storage utilities.
"""

from __future__ import annotations

import hashlib
import shutil
import uuid
from datetime import datetime
from pathlib import Path
from typing import Optional

from fastapi import UploadFile

from app.config import settings
from app.utils.logger import logger


class FileHandler:
    """Manages uploaded invoice file validation and storage."""

    ALLOWED = settings.allowed_extensions_set

    @classmethod
    async def save_upload(cls, file: UploadFile) -> Path:
        """
        Validate and persist an uploaded file.
        Returns the saved file path.
        """
        if not file.filename:
            raise ValueError("Filename is missing from the upload.")

        ext = Path(file.filename).suffix.lower()
        if ext not in cls.ALLOWED:
            raise ValueError(
                f"Unsupported file type '{ext}'. "
                f"Allowed: {', '.join(sorted(cls.ALLOWED))}"
            )

        # Generate unique filename to avoid collisions
        timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
        unique_id = uuid.uuid4().hex[:8]
        safe_name = f"{timestamp}_{unique_id}{ext}"
        dest = settings.UPLOAD_DIR / safe_name

        # Stream file to disk
        content = await file.read()
        size_mb = len(content) / (1024 * 1024)

        if size_mb > settings.MAX_UPLOAD_SIZE_MB:
            raise ValueError(
                f"File size ({size_mb:.1f} MB) exceeds limit "
                f"({settings.MAX_UPLOAD_SIZE_MB} MB)."
            )

        dest.write_bytes(content)
        logger.info(f"Saved upload: {safe_name} ({size_mb:.2f} MB)")
        return dest

    @staticmethod
    def file_hash(path: Path) -> str:
        """SHA-256 hash of a file for deduplication."""
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(8192), b""):
                h.update(chunk)
        return h.hexdigest()

    @staticmethod
    def cleanup(path: Path) -> None:
        """Remove a file if it exists."""
        try:
            if path.exists():
                path.unlink()
                logger.debug(f"Cleaned up: {path.name}")
        except OSError as e:
            logger.warning(f"Failed to clean up {path}: {e}")




