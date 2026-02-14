"""
Optional LLM-based parsing layer.

When enabled (OPENAI_API_KEY set + LLM_ENABLED=true), sends OCR text
to an LLM for structured extraction. Acts as a powerful fallback
when regex/NLP parsers produce low-confidence results.
"""

from __future__ import annotations

import json
from typing import Any, Optional

from app.config import settings
from app.models.schemas import FieldConfidence
from app.utils.logger import logger


EXTRACTION_PROMPT = """You are an expert invoice data extractor. Given the raw OCR text of an invoice, extract the following fields into a JSON object. If a field is not found, use null.

Fields to extract:
- vendor: Company/vendor name
- invoice_number: Invoice number/ID
- invoice_date: Date of the invoice (as string)
- due_date: Payment due date (as string)
- purchase_order: Purchase order number
- currency: Currency code (e.g., USD, EUR)
- subtotal: Subtotal amount (number)
- tax: Tax amount (number)
- discount: Discount amount (number)
- total: Grand total / amount due (number)
- line_items: Array of objects with {description, quantity, unit_price, tax, total}
- payment_method: Payment method or bank info
- vendor_address: Vendor address
- vendor_email: Vendor email
- vendor_phone: Vendor phone

Return ONLY valid JSON, no explanation.

OCR TEXT:
---
{text}
---"""


class LLMParser:
    """
    Uses OpenAI API (or compatible) to extract structured data from OCR text.
    Only active when configured with an API key.
    """

    def __init__(self):
        self.enabled = bool(settings.OPENAI_API_KEY and settings.LLM_ENABLED)
        self._client = None

    @property
    def client(self):
        if self._client is None and self.enabled:
            try:
                from openai import OpenAI
                self._client = OpenAI(api_key=settings.OPENAI_API_KEY)
            except ImportError:
                logger.warning("openai package not installed; LLM parsing disabled")
                self.enabled = False
        return self._client

    def extract(self, text: str) -> Optional[dict[str, FieldConfidence]]:
        """
        Send OCR text to LLM and parse the structured response.
        Returns dict of FieldConfidence objects, or None if disabled/failed.
        """
        if not self.enabled:
            return None

        try:
            # Truncate very long texts to stay within token limits
            truncated = text[:12000]

            response = self.client.chat.completions.create(
                model=settings.LLM_MODEL,
                messages=[
                    {"role": "system", "content": "You extract structured data from invoices. Return only valid JSON."},
                    {"role": "user", "content": EXTRACTION_PROMPT.format(text=truncated)},
                ],
                temperature=0.0,
                max_tokens=2000,
            )

            content = response.choices[0].message.content
            if not content:
                return None

            # Clean up response
            content = content.strip()
            if content.startswith("```"):
                content = content.split("\n", 1)[-1]
                if content.endswith("```"):
                    content = content[:-3]
                content = content.strip()

            data = json.loads(content)
            return self._to_field_confidences(data)

        except json.JSONDecodeError as e:
            logger.warning(f"LLM returned invalid JSON: {e}")
            return None
        except Exception as e:
            logger.error(f"LLM extraction failed: {e}")
            return None

    @staticmethod
    def _to_field_confidences(data: dict[str, Any]) -> dict[str, FieldConfidence]:
        """Convert raw LLM output to FieldConfidence objects."""
        results: dict[str, FieldConfidence] = {}

        field_map = {
            "vendor": "vendor",
            "invoice_number": "invoice_number",
            "invoice_date": "invoice_date",
            "due_date": "due_date",
            "purchase_order": "purchase_order",
            "currency": "currency",
            "subtotal": "subtotal",
            "tax": "tax",
            "discount": "discount",
            "total": "total",
        }

        for llm_key, field_name in field_map.items():
            value = data.get(llm_key)
            if value is not None:
                results[field_name] = FieldConfidence(
                    value=value,
                    confidence=0.85,  # LLM results get good confidence
                    source="llm",
                )

        # Additional fields
        for extra in ["vendor_address", "vendor_email", "vendor_phone", "payment_method"]:
            value = data.get(extra)
            if value:
                results[extra] = FieldConfidence(
                    value=value, confidence=0.80, source="llm"
                )

        return results

    @staticmethod
    def is_available() -> bool:
        """Check if LLM parsing is configured."""
        return bool(settings.OPENAI_API_KEY and settings.LLM_ENABLED)




