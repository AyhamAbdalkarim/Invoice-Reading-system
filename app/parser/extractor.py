"""
Main extraction orchestrator.

HYBRID PIPELINE:
1. Tesseract OCR extracts raw text from the image (fast, ~10s)
2. AI text model (qwen2.5:3b) reads the OCR text and structures it into clean JSON (~15-30s)
3. Result is saved as a JSON file for the web frontend to display as tables

Falls back to regex-only parsing if AI is not available.
"""

from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

from app.config import settings
from app.intelligence.ollama_vision import OllamaVisionParser
from app.ocr.engine import OCREngine
from app.utils.logger import logger


class InvoiceExtractor:
    """
    Extracts invoice data using OCR + AI text analysis.
    """

    def __init__(self):
        self.vision_parser = OllamaVisionParser()
        self.ocr_engine = OCREngine()

    def extract(self, file_path: Path) -> dict[str, Any]:
        """
        Extract invoice data from a file.

        Pipeline:
        1. OCR the document to get raw text
        2. Send text to AI model for intelligent structuring
        3. Save JSON + return to frontend
        """
        start_time = time.time()

        result: dict[str, Any] = {
            "status": "failed",
            "message": "",
            "filename": file_path.name,
            "ai_model": "",
            "processing_time": 0.0,
            "data": None,
        }

        try:
            logger.info(f"Starting extraction: {file_path.name}")

            # ── STEP 1: OCR the document ───────────────────────
            logger.info("Step 1: Running OCR...")
            ocr_result = self.ocr_engine.process_file(file_path)
            ocr_text = ocr_result.full_text

            if not ocr_text.strip():
                result["message"] = "OCR could not extract any text from this document"
                result["processing_time"] = round(time.time() - start_time, 2)
                return result

            ocr_time = round(time.time() - start_time, 1)
            logger.info(
                f"OCR done in {ocr_time}s: {len(ocr_text)} chars, "
                f"{ocr_result.mean_confidence:.1f}% confidence"
            )

            # ── STEP 2: AI structures the text into JSON ───────
            if self.vision_parser.enabled and self.vision_parser.is_available():
                logger.info(f"Step 2: AI analyzing text with {self.vision_parser.model}...")
                ai_data = self.vision_parser.extract_from_text(ocr_text, file_path.name)

                if ai_data:
                    # Add OCR info to metadata
                    meta = ai_data.get("_meta", {})
                    meta["ocr_confidence"] = round(ocr_result.mean_confidence, 1)
                    meta["ocr_chars"] = len(ocr_text)
                    ai_data["_meta"] = meta

                    result["status"] = "success"
                    result["message"] = (
                        f"Extracted by AI ({self.vision_parser.model}) — "
                        f"OCR: {ocr_result.mean_confidence:.0f}% confidence"
                    )
                    result["ai_model"] = self.vision_parser.model
                    result["data"] = ai_data
                    result["processing_time"] = round(time.time() - start_time, 2)
                    logger.info(
                        f"AI extraction success: {file_path.name} "
                        f"in {result['processing_time']}s"
                    )
                    return result
                else:
                    logger.warning("AI returned no data, falling back to regex...")

            # ── FALLBACK: Regex-only parsing ───────────────────
            logger.info("Using regex-only fallback...")
            fallback_data = self._regex_fallback(ocr_text, file_path, ocr_result.mean_confidence)

            if fallback_data:
                result["status"] = "partial"
                result["message"] = f"Extracted by regex (AI unavailable) — OCR: {ocr_result.mean_confidence:.0f}% confidence"
                result["ai_model"] = "Tesseract OCR + Regex"
                result["data"] = fallback_data
            else:
                result["message"] = "Could not extract structured data from this document"

        except Exception as e:
            logger.error(f"Extraction failed: {e}", exc_info=True)
            result["status"] = "failed"
            result["message"] = f"Error: {str(e)}"

        result["processing_time"] = round(time.time() - start_time, 2)
        logger.info(
            f"Extraction finished: {file_path.name} — "
            f"status={result['status']}, time={result['processing_time']}s"
        )
        return result

    def _regex_fallback(
        self, text: str, file_path: Path, ocr_confidence: float
    ) -> Optional[dict[str, Any]]:
        """Basic regex extraction as fallback when AI is not available."""
        try:
            from app.parser.regex_parser import RegexParser
            from app.parser.nlp_parser import NLPParser

            regex_parser = RegexParser()
            nlp_parser = NLPParser()

            # Run regex extraction
            try:
                regex_fields = regex_parser.extract_all(text)
            except Exception as e:
                logger.warning(f"Regex failed: {e}")
                regex_fields = {}

            # Run NLP extraction
            try:
                vendor_fc, _ = nlp_parser.extract_vendor_info(text)
            except Exception:
                vendor_fc = None

            def get_val(key):
                fc = regex_fields.get(key)
                return fc.value if fc and fc.value else None

            data = {
                "vendor_name": (
                    (vendor_fc.value if vendor_fc and vendor_fc.value else None)
                    or get_val("vendor")
                ),
                "invoice_number": get_val("invoice_number"),
                "date": get_val("invoice_date"),
                "currency": get_val("currency"),
                "subtotal": get_val("subtotal"),
                "tax_amount": get_val("tax"),
                "total_discount": get_val("discount"),
                "grand_total": get_val("total"),
                "items": [],
                "notes": f"OCR confidence: {ocr_confidence:.1f}% (regex-only extraction)",
                "_meta": {
                    "source_file": file_path.name,
                    "ai_model": "Tesseract OCR + Regex",
                    "ocr_confidence": round(ocr_confidence, 1),
                    "extracted_at": datetime.now().isoformat(),
                },
            }

            # Save JSON file
            self._save_result_json(file_path.stem, data)
            return data

        except Exception as e:
            logger.error(f"Regex fallback failed: {e}", exc_info=True)
            return None

    @staticmethod
    def _save_result_json(stem: str, data: dict) -> Optional[Path]:
        """Save result as JSON file."""
        try:
            results_dir = settings.RESULTS_DIR
            results_dir.mkdir(parents=True, exist_ok=True)
            path = results_dir / f"{stem}.json"
            with open(path, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
            logger.info(f"Saved result JSON: {path}")
            return path
        except Exception as e:
            logger.error(f"Failed to save result JSON: {e}")
            return None
