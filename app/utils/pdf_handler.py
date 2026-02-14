"""
PDF processing utilities: convert PDF pages to images for OCR.
Supports multi-page invoices.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np

from app.config import settings
from app.utils.logger import logger


def pdf_to_images(pdf_path: Path, dpi: int = 0) -> list[np.ndarray]:
    """
    Convert each page of a PDF to a NumPy image array.
    Uses pdf2image (poppler) as the primary converter,
    falls back to PyMuPDF (fitz) if unavailable.
    """
    dpi = dpi or settings.OCR_DPI
    images: list[np.ndarray] = []

    # Attempt 1: pdf2image (requires poppler)
    try:
        from pdf2image import convert_from_path
        pil_images = convert_from_path(str(pdf_path), dpi=dpi)
        for pil_img in pil_images:
            images.append(np.array(pil_img))
        logger.info(f"PDF converted via pdf2image: {len(images)} page(s)")
        return images
    except Exception as e:
        logger.debug(f"pdf2image unavailable or failed: {e}")

    # Attempt 2: PyMuPDF (fitz)
    try:
        import fitz  # PyMuPDF
        doc = fitz.open(str(pdf_path))
        for page_num in range(len(doc)):
            page = doc[page_num]
            zoom = dpi / 72.0
            mat = fitz.Matrix(zoom, zoom)
            pix = page.get_pixmap(matrix=mat)
            img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(
                pix.height, pix.width, pix.n
            )
            # Convert RGBA to RGB if needed
            if pix.n == 4:
                img = img[:, :, :3]
            images.append(img)
        doc.close()
        logger.info(f"PDF converted via PyMuPDF: {len(images)} page(s)")
        return images
    except Exception as e:
        logger.debug(f"PyMuPDF unavailable or failed: {e}")

    if not images:
        raise RuntimeError(
            "Cannot convert PDF. Install either poppler (pdf2image) or PyMuPDF."
        )

    return images


def is_pdf(file_path: Path) -> bool:
    """Check if a file is a PDF based on extension and magic bytes."""
    if file_path.suffix.lower() != ".pdf":
        return False
    try:
        with open(file_path, "rb") as f:
            header = f.read(5)
        return header == b"%PDF-"
    except Exception:
        return False




