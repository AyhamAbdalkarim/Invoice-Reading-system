"""
AI-powered invoice parser using Ollama (local open-source models).

HYBRID APPROACH (fast, works great on CPU):
1. Tesseract OCR extracts raw text from the image
2. A small fast text LLM (qwen2.5:3b) reads that text and structures it into clean JSON

This avoids slow vision models and gives accurate results in ~20-30 seconds
even on CPU-only machines.

Requirements:
  1. Install Ollama:  https://ollama.com/download
  2. Pull a text model:  ollama pull qwen2.5:3b
  3. Ollama server runs automatically on http://localhost:11434
"""

from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

from app.config import settings
from app.utils.logger import logger


# ── Prompt template for the text LLM ─────────────────────────────────

EXTRACT_PROMPT = """You are an expert invoice and receipt data extractor. 
I will give you the raw OCR text from an invoice/receipt image. 
Extract ALL the information and return a clean JSON object.

Return EXACTLY this JSON structure (use null for fields not found):

{{
  "vendor_name": "store or company name",
  "vendor_address": "full address if visible",
  "vendor_phone": "phone number if visible",
  "invoice_number": "invoice or receipt number",
  "date": "date on the document (any format)",
  "currency": "currency code like USD, EUR, JOD, SAR etc",
  "items": [
    {{
      "name": "item description",
      "barcode": "barcode if shown",
      "quantity": 1,
      "unit_price": 0.00,
      "total": 0.00
    }}
  ],
  "subtotal": 0.00,
  "total_discount": 0.00,
  "tax_rate": "e.g. 16%",
  "tax_amount": 0.00,
  "net_amount": 0.00,
  "grand_total": 0.00,
  "number_of_items": 0,
  "total_savings": 0.00,
  "payment_method": "cash, card, etc.",
  "notes": "any other useful info"
}}

RULES:
- Read EVERY line carefully, extract ALL items
- For vendor name, look at headers AND footers (e.g. "Thank You For Visiting ___")
- For amounts, use numbers only (no currency symbols in number fields)
- If you see "JOD" or "JD", currency is "JOD"
- If a field is not found, use null
- Return ONLY the JSON, nothing else

Here is the OCR text from the invoice:
---
{ocr_text}
---

Return the JSON now:"""


class OllamaVisionParser:
    """
    Hybrid AI parser: OCR text → fast text LLM → structured JSON.
    Uses Ollama with a small fast model (qwen2.5:3b).
    """

    def __init__(self):
        self.base_url = settings.OLLAMA_BASE_URL.rstrip("/")
        self.model = settings.OLLAMA_MODEL
        self.enabled = settings.OLLAMA_ENABLED
        self.timeout = settings.OLLAMA_TIMEOUT
        self._available: Optional[bool] = None

    # ── Public API ────────────────────────────────────────────────────

    def is_available(self) -> bool:
        """Check if Ollama is running and the configured model exists."""
        if not self.enabled:
            return False
        try:
            import requests
            resp = requests.get(f"{self.base_url}/api/tags", timeout=5)
            if resp.status_code != 200:
                self._available = False
                return False
            models = resp.json().get("models", [])
            model_names = [m.get("name", "") for m in models]
            base_model = self.model.split(":")[0]
            found = any(base_model in name for name in model_names)
            if not found:
                logger.warning(
                    f"Ollama model '{self.model}' not found. "
                    f"Available: {model_names}. Run: ollama pull {self.model}"
                )
            self._available = found
            return found
        except Exception as e:
            logger.debug(f"Ollama not available: {e}")
            self._available = False
            return False

    def extract_from_text(self, ocr_text: str, source_filename: str) -> Optional[dict[str, Any]]:
        """
        Send OCR text to the AI model and get structured JSON back.

        Args:
            ocr_text: Raw text extracted by Tesseract OCR.
            source_filename: Original filename for metadata.

        Returns:
            Clean dict with invoice data, or None if failed.
        """
        if not self.enabled:
            logger.info("Ollama AI is disabled")
            return None

        if self._available is None:
            self.is_available()
        if not self._available:
            logger.warning("Ollama AI is not available")
            return None

        if not ocr_text or len(ocr_text.strip()) < 10:
            logger.warning("OCR text too short for AI extraction")
            return None

        try:
            logger.info(f"Sending {len(ocr_text)} chars of OCR text to AI model: {self.model}")

            # Build the prompt
            prompt = EXTRACT_PROMPT.format(ocr_text=ocr_text)

            # Call the model
            data = self._call_model(prompt)

            if not data:
                logger.warning("AI returned no data")
                return None

            # Add metadata
            data["_meta"] = {
                "source_file": source_filename,
                "ai_model": self.model,
                "extraction_method": "OCR + AI text analysis",
                "extracted_at": datetime.now().isoformat(),
            }

            # Save JSON file
            stem = Path(source_filename).stem
            json_path = self._save_json(stem, data)
            if json_path:
                data["_meta"]["json_file"] = json_path.name
                logger.info(f"AI result saved: {json_path}")

            return data

        except Exception as e:
            logger.error(f"AI text extraction failed: {e}", exc_info=True)
            return None

    # For backward compatibility
    def read_invoice(self, file_path: Path) -> Optional[dict[str, Any]]:
        """
        Full pipeline: OCR the file, then send text to AI.
        """
        try:
            from app.ocr.engine import OCREngine

            ocr_engine = OCREngine()
            ocr_result = ocr_engine.process_file(file_path)
            text = ocr_result.full_text

            if not text.strip():
                logger.warning("OCR produced no text")
                return None

            logger.info(
                f"OCR extracted {len(text)} chars, "
                f"{ocr_result.mean_confidence:.1f}% confidence"
            )

            return self.extract_from_text(text, file_path.name)

        except Exception as e:
            logger.error(f"Full pipeline failed: {e}", exc_info=True)
            return None

    # ── Internal helpers ──────────────────────────────────────────────

    def _call_model(self, prompt: str) -> Optional[dict]:
        """Send a prompt to the Ollama text model and parse JSON response."""
        import requests

        payload = {
            "model": self.model,
            "messages": [
                {
                    "role": "user",
                    "content": prompt,
                }
            ],
            "stream": False,
            "format": "json",
            "options": {
                "temperature": 0.1,
                "num_predict": 4096,
            },
        }

        resp = requests.post(
            f"{self.base_url}/api/chat",
            json=payload,
            timeout=self.timeout,
        )

        if resp.status_code != 200:
            logger.error(f"Ollama HTTP {resp.status_code}: {resp.text[:200]}")
            return None

        content = resp.json().get("message", {}).get("content", "")
        if not content:
            logger.warning("AI returned empty response")
            return None

        logger.info(f"AI response: {len(content)} chars")
        return self._parse_json(content)

    @staticmethod
    def _parse_json(content: str) -> Optional[dict]:
        """Parse JSON from model response."""
        content = content.strip()

        # Direct parse
        try:
            return json.loads(content)
        except json.JSONDecodeError:
            pass

        # Find JSON in markdown fences
        m = re.search(r"```(?:json)?\s*\n?(.*?)\n?```", content, re.DOTALL)
        if m:
            try:
                return json.loads(m.group(1).strip())
            except json.JSONDecodeError:
                pass

        # Find any JSON object
        m = re.search(r"\{.*\}", content, re.DOTALL)
        if m:
            try:
                return json.loads(m.group(0))
            except json.JSONDecodeError:
                pass

        logger.warning(f"Could not parse AI JSON: {content[:200]}")
        return None

    @staticmethod
    def _save_json(stem: str, data: dict) -> Optional[Path]:
        """Save the extracted data as a JSON file in the results directory."""
        try:
            results_dir = settings.RESULTS_DIR
            results_dir.mkdir(parents=True, exist_ok=True)
            json_path = results_dir / f"{stem}.json"
            with open(json_path, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
            return json_path
        except Exception as e:
            logger.error(f"Failed to save JSON: {e}")
            return None

    def get_model_info(self) -> dict:
        """Get info about the currently configured model."""
        return {
            "enabled": self.enabled,
            "model": self.model,
            "base_url": self.base_url,
            "available": self._available if self._available is not None else "not checked",
        }
