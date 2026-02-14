"""
Vendor detection and template matching.

When a vendor is recognized (from the database of previously seen vendors),
stored field hints and extraction patterns are applied for higher accuracy.
When a new vendor appears the system learns from the extraction.
"""

from __future__ import annotations

import re
from difflib import SequenceMatcher
from typing import Any, Optional

from app.models.database import db
from app.models.schemas import FieldConfidence
from app.utils.logger import logger


class VendorDetector:
    """
    Detects known vendors and applies learned extraction templates.
    Automatically stores new vendor patterns for future use.
    """

    SIMILARITY_THRESHOLD = 0.75  # fuzzy match threshold for vendor names

    def detect(self, text: str, candidate_name: str = "") -> Optional[dict[str, Any]]:
        """
        Try to match the invoice text or candidate vendor name
        against known vendor templates.

        Returns the template dict if found, else None.
        """
        known_vendors = db.get_all_vendor_names()

        if not known_vendors:
            return None

        # Strategy 1: exact / fuzzy match on candidate name
        if candidate_name:
            for vname in known_vendors:
                sim = self._similarity(candidate_name.lower(), vname.lower())
                if sim >= self.SIMILARITY_THRESHOLD:
                    template = db.get_vendor_template(vname)
                    if template:
                        logger.info(f"Vendor matched: '{candidate_name}' → '{vname}' (sim={sim:.2f})")
                        return template

        # Strategy 2: search for known vendor names in the OCR text
        text_lower = text[:3000].lower()
        for vname in known_vendors:
            # Check if vendor name appears in text
            if vname.lower() in text_lower:
                template = db.get_vendor_template(vname)
                if template:
                    logger.info(f"Vendor detected in text: '{vname}'")
                    return template

            # Also check partial / fuzzy on first 5 lines
            for line in text_lower.split("\n")[:10]:
                if self._similarity(line.strip(), vname.lower()) >= self.SIMILARITY_THRESHOLD:
                    template = db.get_vendor_template(vname)
                    if template:
                        logger.info(f"Vendor fuzzy-matched in header: '{vname}'")
                        return template

        return None

    def learn_vendor(
        self,
        vendor_name: str,
        extracted_fields: dict[str, FieldConfidence],
        text: str,
    ) -> None:
        """
        Store / update a vendor template based on a successful extraction.
        Records patterns that can help future extractions.
        """
        if not vendor_name or len(vendor_name) < 2:
            return

        # Build pattern hints from the text around each field
        patterns: dict[str, str] = {}
        field_hints: dict[str, Any] = {}

        for field_name, fc in extracted_fields.items():
            if fc.value and fc.confidence >= 0.6:
                # Store the regex context surrounding the value
                value_str = str(fc.value)
                escaped = re.escape(value_str)
                # Find context around the value in text
                match = re.search(
                    rf"(.{{0,50}}){escaped}(.{{0,50}})",
                    text, re.IGNORECASE
                )
                if match:
                    prefix = match.group(1).strip()
                    suffix = match.group(2).strip()
                    patterns[field_name] = f"{prefix}|||{suffix}"
                    field_hints[field_name] = {
                        "source": fc.source,
                        "confidence": fc.confidence,
                    }

        db.save_vendor_template(vendor_name, patterns, field_hints)
        logger.info(f"Learned/updated template for vendor: '{vendor_name}'")

    def apply_template(
        self, template: dict[str, Any], text: str
    ) -> dict[str, FieldConfidence]:
        """
        Apply a stored vendor template to extract fields.
        Uses the stored prefix/suffix patterns to locate values.
        """
        results: dict[str, FieldConfidence] = {}
        patterns = template.get("patterns", {})

        for field_name, pattern_str in patterns.items():
            if "|||" not in pattern_str:
                continue

            prefix, suffix = pattern_str.split("|||", 1)
            prefix_esc = re.escape(prefix) if prefix else ""
            suffix_esc = re.escape(suffix) if suffix else ""

            # Build a regex to find the value between prefix and suffix
            regex = rf"{prefix_esc}\s*(.+?)\s*{suffix_esc}" if suffix_esc else rf"{prefix_esc}\s*(.+?)(?:\n|$)"
            try:
                m = re.search(regex, text, re.IGNORECASE)
                if m:
                    value = m.group(1).strip()
                    if value:
                        results[field_name] = FieldConfidence(
                            value=value,
                            confidence=0.75,
                            source="template",
                        )
            except re.error:
                continue

        return results

    # ── Utilities ───────────────────────────────────────────────────────

    @staticmethod
    def _similarity(a: str, b: str) -> float:
        return SequenceMatcher(None, a, b).ratio()




