"""
NLP-based parsing layer for invoice data extraction.

Combines named-entity recognition, keyword proximity analysis,
and structural heuristics to extract fields that regex may miss.
"""

from __future__ import annotations

import re
from typing import Optional

from app.models.schemas import FieldConfidence, VendorInfo, PaymentInfo
from app.utils.logger import logger


class NLPParser:
    """
    Extract invoice fields using NLP heuristics:
    - Keyword-proximity based extraction
    - Structural analysis (top-of-document = vendor, etc.)
    - Entity-type classification for addresses, names, etc.
    """

    # ── Address-related patterns ────────────────────────────────────────
    ADDRESS_INDICATORS = [
        r"\d+\s+[A-Za-z]+\s+(?:St|Street|Ave|Avenue|Rd|Road|Blvd|Boulevard|Dr|Drive|Ln|Lane|Way|Ct|Court|Pl|Place)",
        r"(?:Suite|Ste|Apt|Unit|Floor|Fl)\s*\.?\s*\d+",
        r"[A-Z][a-z]+(?:\s[A-Z][a-z]+)*,?\s+[A-Z]{2}\s+\d{5}",  # City, ST ZIP
        r"\b\d{5}(?:-\d{4})?\b",  # US ZIP
        r"\b[A-Z]\d[A-Z]\s*\d[A-Z]\d\b",  # Canadian postal
        r"\bP\.?O\.?\s*Box\s*\d+",
    ]

    # Payment / bank patterns
    IBAN_RE = re.compile(r"\b[A-Z]{2}\d{2}\s?[\dA-Z]{4}\s?[\dA-Z]{4}\s?[\dA-Z]{4}(?:\s?[\dA-Z]{4}){0,4}\b")
    SWIFT_RE = re.compile(r"\b[A-Z]{4}[A-Z]{2}[A-Z0-9]{2}(?:[A-Z0-9]{3})?\b")
    ACCOUNT_RE = re.compile(r"(?:account|acct|a/c)\s*(?:#|no\.?|number)?[\s:]*(\d[\d\-\s]{5,})", re.IGNORECASE)
    ROUTING_RE = re.compile(r"(?:routing|sort\s*code|BSB)[\s:]*(\d[\d\-\s]{5,})", re.IGNORECASE)
    BANK_NAME_RE = re.compile(r"(?:bank|banque|البنك)[\s:]*([A-Za-z\s]+?)(?:\n|$|,|\.)", re.IGNORECASE)
    PAYMENT_METHOD_RE = re.compile(
        r"(?:payment\s*(?:method|terms?|via)|pay\s*by|paid\s*(?:by|via))[\s:]*(.+?)(?:\n|$)",
        re.IGNORECASE,
    )

    def extract_vendor_info(self, text: str) -> tuple[FieldConfidence, VendorInfo]:
        """
        Extract vendor name and contact info.
        Heuristic: vendor info is typically in the first ~15 lines.
        """
        lines = text.split("\n")
        top_lines = lines[:20]  # focus on document header
        vendor_name = ""
        vendor_conf = 0.0

        # Strategy 1: First substantial non-generic line is likely the company name
        for line in top_lines:
            cleaned = line.strip()
            if not cleaned or len(cleaned) < 3:
                continue
            # Skip lines that are clearly not a vendor name
            lower = cleaned.lower()
            skip_words = {
                "invoice", "bill", "receipt", "statement", "tax",
                "date", "page", "tel", "fax", "email", "www",
                "phone", "address", "to:", "from:", "ship to",
                "bill to", "sold to",
            }
            if any(lower.startswith(sw) for sw in skip_words):
                continue
            if re.match(r"^\d+[-/]\d+", cleaned):  # date-like
                continue
            if "@" in cleaned or cleaned.startswith("http"):
                continue

            # This line is likely the vendor name
            vendor_name = cleaned
            vendor_conf = 0.70
            break

        # Strategy 2: Look for explicit "From:" or company indicators
        from_match = re.search(
            r"(?:from|seller|supplier|vendor|biller)[\s:]+(.+?)(?:\n|$)",
            text[:2000], re.IGNORECASE
        )
        if from_match:
            candidate = from_match.group(1).strip()
            if len(candidate) >= 3:
                vendor_name = candidate
                vendor_conf = 0.80

        # Build VendorInfo
        info = VendorInfo(name=vendor_name)
        info.address = self._extract_address(text[:3000])
        info.email = self._extract_first_match(
            re.compile(r"[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}"),
            text[:3000],
        )
        info.phone = self._extract_first_match(
            re.compile(r"(?:tel|phone|ph|fax)[\s.:]*([+\d\s\-()]{7,})", re.IGNORECASE),
            text[:3000],
        )
        info.website = self._extract_first_match(
            re.compile(r"(?:https?://)?(?:www\.)?[a-zA-Z0-9\-]+\.[a-zA-Z]{2,}(?:/[^\s]*)?"),
            text[:3000],
        )

        # Tax ID
        tax_match = re.search(
            r"(?:tax\s*id|tin|vat\s*(?:no|id|reg)|EIN|ABN|TRN|CR)[\s.:]*([A-Za-z0-9\-]+)",
            text[:3000], re.IGNORECASE
        )
        if tax_match:
            info.tax_id = tax_match.group(1).strip()

        fc = FieldConfidence(value=vendor_name, confidence=vendor_conf, source="nlp")
        return fc, info

    def extract_payment_info(self, text: str) -> PaymentInfo:
        """Extract payment method and bank details."""
        info = PaymentInfo()

        # Payment method
        pm = self.PAYMENT_METHOD_RE.search(text)
        if pm:
            info.method = pm.group(1).strip()[:100]

        # IBAN
        iban = self.IBAN_RE.search(text)
        if iban:
            info.iban = iban.group().replace(" ", "")

        # SWIFT/BIC
        swift = self.SWIFT_RE.search(text)
        if swift:
            info.swift_bic = swift.group()

        # Account number
        acct = self.ACCOUNT_RE.search(text)
        if acct:
            info.account_number = acct.group(1).strip()

        # Routing / sort code
        routing = self.ROUTING_RE.search(text)
        if routing:
            info.routing_number = routing.group(1).strip()

        # Bank name
        bank = self.BANK_NAME_RE.search(text)
        if bank:
            info.bank_name = bank.group(1).strip()[:80]

        return info

    def detect_document_language(self, text: str) -> str:
        """
        Simple heuristic language detection based on keyword frequency.
        Returns ISO 639-1 code.
        """
        lang_keywords = {
            "en": ["invoice", "total", "date", "amount", "payment", "due", "tax", "subtotal"],
            "de": ["rechnung", "betrag", "datum", "gesamt", "steuer", "zahlung", "menge"],
            "fr": ["facture", "total", "date", "montant", "paiement", "taxe", "quantité"],
            "ar": ["فاتورة", "المجموع", "تاريخ", "المبلغ", "ضريبة", "الكمية"],
            "es": ["factura", "total", "fecha", "importe", "pago", "impuesto", "cantidad"],
        }

        lower = text.lower()
        scores = {}
        for lang, keywords in lang_keywords.items():
            scores[lang] = sum(1 for kw in keywords if kw in lower)

        best = max(scores, key=scores.get)  # type: ignore[arg-type]
        return best if scores[best] >= 2 else "en"

    # ── Private helpers ─────────────────────────────────────────────────

    def _extract_address(self, text: str) -> str:
        """Extract the most likely address block."""
        for pattern in self.ADDRESS_INDICATORS:
            m = re.search(pattern, text, re.IGNORECASE | re.MULTILINE)
            if m:
                # Grab surrounding context
                start = max(0, m.start() - 80)
                end = min(len(text), m.end() + 80)
                block = text[start:end]
                # Clean up to just the address lines
                lines = [l.strip() for l in block.split("\n") if l.strip()]
                address_lines = []
                for line in lines:
                    if len(line) > 5 and not line.lower().startswith(("invoice", "date", "bill")):
                        address_lines.append(line)
                    if len(address_lines) >= 4:
                        break
                if address_lines:
                    return ", ".join(address_lines)
        return ""

    @staticmethod
    def _extract_first_match(pattern: re.Pattern, text: str) -> str:
        m = pattern.search(text)
        return m.group().strip() if m else ""




