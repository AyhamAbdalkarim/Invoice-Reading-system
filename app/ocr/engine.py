"""
OCR engine layer — wraps Tesseract and provides word-level output
with bounding boxes and per-word confidence scores.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np
import pytesseract

from app.config import settings
from app.ocr.preprocessor import ImagePreprocessor
from app.utils.logger import logger
from app.utils.pdf_handler import is_pdf, pdf_to_images


# Point Tesseract to custom path if configured
if settings.TESSERACT_CMD:
    pytesseract.pytesseract.tesseract_cmd = settings.TESSERACT_CMD


class OCRWord:
    """A single word detected by OCR with metadata."""

    __slots__ = ("text", "confidence", "x", "y", "w", "h", "block", "line", "page")

    def __init__(
        self,
        text: str,
        confidence: float,
        x: int, y: int, w: int, h: int,
        block: int = 0,
        line: int = 0,
        page: int = 0,
    ):
        self.text = text
        self.confidence = confidence
        self.x = x
        self.y = y
        self.w = w
        self.h = h
        self.block = block
        self.line = line
        self.page = page

    def __repr__(self) -> str:
        return f"OCRWord('{self.text}', conf={self.confidence:.0f})"


class OCRResult:
    """Aggregated OCR output for one or more pages."""

    def __init__(self):
        self.words: list[OCRWord] = []
        self.full_text: str = ""
        self.page_texts: list[str] = []
        self.mean_confidence: float = 0.0
        self.page_count: int = 0

    def add_page(self, words: list[OCRWord], text: str, page_num: int) -> None:
        self.page_texts.append(text)
        for w in words:
            w.page = page_num
            self.words.append(w)
        self.page_count += 1
        self._update_stats()

    def _update_stats(self) -> None:
        self.full_text = "\n\n--- PAGE BREAK ---\n\n".join(self.page_texts)
        valid = [w.confidence for w in self.words if w.confidence >= 0]
        self.mean_confidence = sum(valid) / len(valid) if valid else 0.0

    def get_lines(self, page: Optional[int] = None) -> list[list[OCRWord]]:
        """Group words into lines based on block/line indices."""
        from itertools import groupby

        words = self.words if page is None else [w for w in self.words if w.page == page]
        lines: list[list[OCRWord]] = []
        for _, group in groupby(words, key=lambda w: (w.page, w.block, w.line)):
            line_words = list(group)
            if any(w.text.strip() for w in line_words):
                lines.append(line_words)
        return lines


class OCREngine:
    """
    Main OCR engine: loads an image or PDF, preprocesses it,
    and returns structured OCR results with word-level detail.
    """

    def __init__(self, preprocessor: Optional[ImagePreprocessor] = None):
        self.preprocessor = preprocessor or ImagePreprocessor()
        self.lang = settings.TESSERACT_LANG
        self.psm = settings.OCR_PSM

    # ── Public API ──────────────────────────────────────────────────────

    def process_file(self, file_path: Path) -> OCRResult:
        """
        Process an invoice file (image or PDF) and return OCR results.
        Multi-page PDFs are handled automatically.
        """
        result = OCRResult()

        if is_pdf(file_path):
            images = pdf_to_images(file_path)
            logger.info(f"Processing PDF with {len(images)} page(s)")
        else:
            img = cv2.imread(str(file_path))
            if img is None:
                raise ValueError(f"Cannot read image file: {file_path}")
            images = [img]

        for page_num, img in enumerate(images, start=1):
            words, text = self._ocr_image(img, page_num)
            result.add_page(words, text, page_num)
            logger.info(
                f"Page {page_num}: {len(words)} words, "
                f"mean confidence {result.mean_confidence:.1f}%"
            )

        return result

    # ── Internal ────────────────────────────────────────────────────────

    def _ocr_image(self, image: np.ndarray, page_num: int = 1) -> tuple[list[OCRWord], str]:
        """Run preprocessing + Tesseract on a single image."""
        # Orientation detection on raw image
        orientation = self.preprocessor.detect_orientation(image)
        if orientation != 0:
            image = self.preprocessor.correct_orientation(image, orientation)
            logger.debug(f"Page {page_num}: corrected orientation by {orientation}°")

        # Preprocess
        processed = self.preprocessor.process(image)

        # Tesseract config
        custom_config = (
            f"--oem 3 --psm {self.psm} "
            f"-l {self.lang}"
        )

        # Get word-level data
        try:
            data = pytesseract.image_to_data(
                processed, config=custom_config, output_type=pytesseract.Output.DICT
            )
        except pytesseract.TesseractError as e:
            # Fallback: try English only
            logger.warning(f"Tesseract error with multi-lang, falling back to eng: {e}")
            fallback_config = f"--oem 3 --psm {self.psm} -l eng"
            data = pytesseract.image_to_data(
                processed, config=fallback_config, output_type=pytesseract.Output.DICT
            )

        words: list[OCRWord] = []
        n = len(data["text"])
        for i in range(n):
            text = str(data["text"][i]).strip()
            if not text:
                continue
            conf = float(data["conf"][i])
            words.append(
                OCRWord(
                    text=text,
                    confidence=conf,
                    x=int(data["left"][i]),
                    y=int(data["top"][i]),
                    w=int(data["width"][i]),
                    h=int(data["height"][i]),
                    block=int(data["block_num"][i]),
                    line=int(data["line_num"][i]),
                    page=page_num,
                )
            )

        # Full text (preserving layout)
        full_text = pytesseract.image_to_string(processed, config=custom_config)

        return words, full_text.strip()

    # ── Utility ─────────────────────────────────────────────────────────

    @staticmethod
    def is_tesseract_available() -> bool:
        """Check if Tesseract is installed and accessible."""
        try:
            version = pytesseract.get_tesseract_version()
            logger.info(f"Tesseract version: {version}")
            return True
        except Exception:
            return False




