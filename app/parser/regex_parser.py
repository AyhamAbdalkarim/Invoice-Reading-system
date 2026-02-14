"""
Regex-based field extraction for invoice data.

Uses an extensive set of patterns that work across common invoice
layouts, languages, and vendor formats. Each pattern returns a
value and a confidence score.
"""

from __future__ import annotations

import re
from typing import Any, Optional

from app.models.schemas import FieldConfidence
from app.utils.logger import logger


class RegexParser:
    """
    Extract structured fields from raw OCR text using regex patterns.
    Does NOT rely on fixed coordinates — purely text-based.
    """

    # ── Multi-language keyword variants ─────────────────────────────────
    # Each field has a list of (pattern, group_index) tuples.
    # Patterns are tried in order; first match wins.

    INVOICE_NUMBER_PATTERNS = [
        # English
        (r"(?:invoice|inv|bill)\s*(?:#|no\.?|number|num)[\s:]*([A-Za-z0-9\-/]+)", 1),
        (r"(?:invoice|inv)\s*[\s:]+([A-Za-z0-9\-/]+)", 1),
        (r"(?:#|No\.?)\s*:?\s*([A-Z]{0,5}\d{3,}[A-Za-z0-9\-]*)", 1),
        # German
        (r"(?:Rechnungsnummer|Rechnung\s*Nr)[\s.:]*([A-Za-z0-9\-/]+)", 1),
        # French
        (r"(?:Facture|N°\s*facture)[\s.:]*([A-Za-z0-9\-/]+)", 1),
        # Arabic
        (r"(?:رقم\s*الفاتورة|فاتورة\s*رقم)[\s.:]*([A-Za-z0-9\-/\u0660-\u0669]+)", 1),
        # Spanish
        (r"(?:Factura|Nro\.?\s*de\s*factura)[\s.:]*([A-Za-z0-9\-/]+)", 1),
    ]

    # Inner date fragments (no outer capture group — safe to embed)
    _DATE_FRAG = (
        r"\d{4}[-/]\d{1,2}[-/]\d{1,2}"                                          # ISO  2024-01-15
        r"|\d{1,2}[-/]\d{1,2}[-/]\d{4}"                                         # US   01/15/2024
        r"|\d{1,2}\.\d{1,2}\.\d{4}"                                             # EU   15.01.2024
        r"|\d{1,2}\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*[\s,]+\d{4}"  # 15 Jan 2024
        r"|(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{1,2}[\s,]+\d{4}" # Jan 15, 2024
    )

    # Standalone date patterns (with capture group for fallback search)
    DATE_PATTERNS = [
        r"(\d{4}[-/]\d{1,2}[-/]\d{1,2})",
        r"(\d{1,2}[-/]\d{1,2}[-/]\d{4})",
        r"(\d{1,2}\.\d{1,2}\.\d{4})",
        r"(\d{1,2}\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*[\s,]+\d{4})",
        r"((?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{1,2}[\s,]+\d{4})",
    ]

    INVOICE_DATE_PATTERNS = [
        (r"(?:invoice\s*date|date\s*of\s*invoice|issue\s*date|date\s*issued|billed?\s*date|Rechnungsdatum|date\s*de\s*facture|تاريخ\s*الفاتورة|fecha)[\s:]*(" + _DATE_FRAG + ")", 1),
    ]

    DUE_DATE_PATTERNS = [
        (r"(?:due\s*date|payment\s*due|pay\s*by|date\s*due|Fälligkeitsdatum|date\s*d['']échéance|تاريخ\s*الاستحقاق|fecha\s*de\s*vencimiento)[\s:]*(" + _DATE_FRAG + ")", 1),
    ]

    PO_PATTERNS = [
        (r"(?:purchase\s*order|P\.?O\.?\s*(?:#|No\.?|Number)|PO)[\s:]*([A-Za-z0-9\-/]+)", 1),
        (r"(?:Bestellnummer|Bon\s*de\s*commande)[\s:]*([A-Za-z0-9\-/]+)", 1),
    ]

    CURRENCY_PATTERNS = [
        (r"(?:currency|devise|Währung|العملة)[\s:]*([A-Z]{3})", 1),
        (r"\b(USD|EUR|GBP|JPY|CAD|AUD|CHF|CNY|INR|SAR|AED|KWD|QAR|BHD|OMR|EGP|JOD|IQD)\b", 1),
        (r"(\$|€|£|¥|﷼|د\.إ)", 1),
    ]

    CURRENCY_SYMBOL_MAP = {
        "$": "USD", "€": "EUR", "£": "GBP", "¥": "JPY",
        "﷼": "SAR", "د.إ": "AED",
    }

    # ── Amount patterns ─────────────────────────────────────────────────

    AMOUNT_RE = r"[\$€£¥]?\s*[\d,]+\.?\d*"

    SUBTOTAL_PATTERNS = [
        (rf"(?:sub\s*total|subtotal|net\s*(?:amount|total)|Zwischensumme|sous[\s-]total|المجموع\s*الفرعي)[\s:]*({AMOUNT_RE})", 1),
    ]

    TAX_PATTERNS = [
        (rf"(?:(?:sales\s*)?tax|VAT|TVA|GST|HST|MwSt|Steuer|ضريبة|IVA)[\s:]*({AMOUNT_RE})", 1),
        (rf"(?:tax|VAT|TVA)\s*\(?\s*\d+\.?\d*\s*%?\s*\)?[\s:]*({AMOUNT_RE})", 1),
    ]

    DISCOUNT_PATTERNS = [
        (rf"(?:discount|Rabatt|remise|خصم|descuento)[\s:]*-?\s*({AMOUNT_RE})", 1),
    ]

    TOTAL_PATTERNS = [
        (rf"(?:grand\s*total|total\s*(?:due|amount|payable)|amount\s*due|balance\s*due|Gesamtbetrag|total\s*(?:général|TTC)|الإجمالي|المبلغ\s*الكلي|total\s*a\s*pagar)[\s:]*({AMOUNT_RE})", 1),
        (rf"(?:total)[\s:]*({AMOUNT_RE})", 1),
    ]

    # ── Vendor / company detection ──────────────────────────────────────

    VENDOR_EXCLUSION_WORDS = {
        "invoice", "bill", "receipt", "statement", "tax", "date", "total",
        "subtotal", "amount", "payment", "due", "to", "from", "ship",
        "sold", "page", "of",
    }

    EMAIL_RE = re.compile(r"[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}")
    PHONE_RE = re.compile(r"(?:\+?\d{1,3}[\s\-]?)?\(?\d{2,4}\)?[\s\-]?\d{3,4}[\s\-]?\d{3,4}")
    URL_RE = re.compile(r"(?:https?://)?(?:www\.)?[a-zA-Z0-9\-]+\.[a-zA-Z]{2,}(?:/[^\s]*)?")
    TAX_ID_RE = re.compile(r"(?:tax\s*id|tin|vat\s*(?:no|id|number|reg)|EIN|ABN|GST\s*No|Tax\s*Reg)[\s.:]*([A-Za-z0-9\-]+)", re.IGNORECASE)

    # ════════════════════════════════════════════════════════════════════
    #  Public API
    # ════════════════════════════════════════════════════════════════════

    def extract_all(self, text: str) -> dict[str, FieldConfidence]:
        """Run all extractors and return a dict of FieldConfidence objects."""
        results: dict[str, FieldConfidence] = {}

        results["invoice_number"] = self._extract_pattern(text, self.INVOICE_NUMBER_PATTERNS, "invoice_number")
        results["invoice_date"] = self._extract_date(text, self.INVOICE_DATE_PATTERNS, "invoice_date")
        results["due_date"] = self._extract_date(text, self.DUE_DATE_PATTERNS, "due_date")
        results["purchase_order"] = self._extract_pattern(text, self.PO_PATTERNS, "purchase_order")
        results["currency"] = self._extract_currency(text)
        results["subtotal"] = self._extract_amount(text, self.SUBTOTAL_PATTERNS, "subtotal")
        results["tax"] = self._extract_amount(text, self.TAX_PATTERNS, "tax")
        results["discount"] = self._extract_amount(text, self.DISCOUNT_PATTERNS, "discount")
        results["total"] = self._extract_amount(text, self.TOTAL_PATTERNS, "total")
        results["vendor_email"] = self._extract_email(text)
        results["vendor_phone"] = self._extract_phone(text)
        results["vendor_website"] = self._extract_url(text)
        results["vendor_tax_id"] = self._extract_tax_id(text)

        # Fallback: if no labelled date found, try generic dates
        if not results["invoice_date"].value:
            results["invoice_date"] = self._extract_first_date(text)

        return results

    # ════════════════════════════════════════════════════════════════════
    #  Private helpers
    # ════════════════════════════════════════════════════════════════════

    # ── Safe regex helper ─────────────────────────────────────────────

    @staticmethod
    def _safe_search(pattern: str, text: str, flags: int = 0):
        """Run re.search, returning None on any regex or runtime error."""
        try:
            return re.search(pattern, text, flags)
        except (re.error, RecursionError, OverflowError) as e:
            logger.debug(f"Regex error (skipped): {e}")
            return None

    # ── Per-field extraction ───────────────────────────────────────────

    def _extract_pattern(
        self, text: str, patterns: list[tuple[str, int]], field_name: str
    ) -> FieldConfidence:
        for pat, group in patterns:
            m = self._safe_search(pat, text, re.IGNORECASE | re.MULTILINE)
            if m:
                value = m.group(group).strip()
                if value:
                    conf = 0.85 if len(value) >= 3 else 0.60
                    logger.debug(f"Regex [{field_name}]: '{value}' (conf={conf})")
                    return FieldConfidence(value=value, confidence=conf, source="regex")
        return FieldConfidence(value="", confidence=0.0, source="regex")

    def _extract_date(
        self, text: str, patterns: list[tuple[str, int]], field_name: str
    ) -> FieldConfidence:
        for pat, group in patterns:
            m = self._safe_search(pat, text, re.IGNORECASE | re.MULTILINE)
            if m:
                value = m.group(group).strip()
                if value:
                    logger.debug(f"Regex [{field_name}]: '{value}'")
                    return FieldConfidence(value=value, confidence=0.85, source="regex")
        return FieldConfidence(value="", confidence=0.0, source="regex")

    def _extract_first_date(self, text: str) -> FieldConfidence:
        """Fallback: find the first date-like string in the document."""
        for pat in self.DATE_PATTERNS:
            m = self._safe_search(pat, text, re.IGNORECASE)
            if m:
                return FieldConfidence(value=m.group(1).strip(), confidence=0.50, source="regex_fallback")
        return FieldConfidence(value="", confidence=0.0, source="regex")

    def _extract_currency(self, text: str) -> FieldConfidence:
        for pat, group in self.CURRENCY_PATTERNS:
            m = self._safe_search(pat, text, re.IGNORECASE)
            if m:
                raw = m.group(group).strip()
                value = self.CURRENCY_SYMBOL_MAP.get(raw, raw.upper())
                return FieldConfidence(value=value, confidence=0.80, source="regex")
        return FieldConfidence(value="", confidence=0.0, source="regex")

    def _extract_amount(
        self, text: str, patterns: list[tuple[str, int]], field_name: str
    ) -> FieldConfidence:
        for pat, group in patterns:
            m = self._safe_search(pat, text, re.IGNORECASE | re.MULTILINE)
            if m:
                raw = m.group(group).strip()
                value = self._parse_number(raw)
                if value is not None:
                    logger.debug(f"Regex [{field_name}]: {value}")
                    return FieldConfidence(value=value, confidence=0.80, source="regex")
        return FieldConfidence(value=None, confidence=0.0, source="regex")

    def _extract_email(self, text: str) -> FieldConfidence:
        m = self.EMAIL_RE.search(text)
        if m:
            return FieldConfidence(value=m.group(), confidence=0.90, source="regex")
        return FieldConfidence(value="", confidence=0.0, source="regex")

    def _extract_phone(self, text: str) -> FieldConfidence:
        m = self.PHONE_RE.search(text)
        if m:
            return FieldConfidence(value=m.group().strip(), confidence=0.70, source="regex")
        return FieldConfidence(value="", confidence=0.0, source="regex")

    def _extract_url(self, text: str) -> FieldConfidence:
        m = self.URL_RE.search(text)
        if m:
            return FieldConfidence(value=m.group().strip(), confidence=0.75, source="regex")
        return FieldConfidence(value="", confidence=0.0, source="regex")

    def _extract_tax_id(self, text: str) -> FieldConfidence:
        m = self.TAX_ID_RE.search(text)
        if m:
            return FieldConfidence(value=m.group(1).strip(), confidence=0.80, source="regex")
        return FieldConfidence(value="", confidence=0.0, source="regex")

    # ── Number parsing ──────────────────────────────────────────────────

    @staticmethod
    def _parse_number(raw: str) -> Optional[float]:
        """
        Parse a number string, handling various formats:
        1,234.56 | 1.234,56 | 1234.56 | 1234 | $1,234.56
        """
        if not raw:
            return None
        # Strip currency symbols and spaces
        cleaned = re.sub(r"[^\d.,\-]", "", raw)
        if not cleaned:
            return None

        try:
            # Detect European format (1.234,56)
            if "," in cleaned and "." in cleaned:
                if cleaned.rindex(",") > cleaned.rindex("."):
                    # European: 1.234,56
                    cleaned = cleaned.replace(".", "").replace(",", ".")
                else:
                    # US: 1,234.56
                    cleaned = cleaned.replace(",", "")
            elif "," in cleaned:
                # Could be European decimal (1234,56) or US thousands (1,234)
                parts = cleaned.split(",")
                if len(parts) == 2 and len(parts[1]) == 2:
                    cleaned = cleaned.replace(",", ".")  # likely decimal
                else:
                    cleaned = cleaned.replace(",", "")
            return round(float(cleaned), 2)
        except (ValueError, IndexError):
            return None


