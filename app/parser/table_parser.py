"""
Line-item / table extraction from OCR text and word-level data.

Uses heuristics to detect table headers, align columns,
and extract individual line items without relying on fixed coordinates.
"""

from __future__ import annotations

import re
from typing import Optional

from app.models.schemas import LineItem
from app.ocr.engine import OCRResult, OCRWord
from app.utils.logger import logger


class TableParser:
    """
    Detects and parses tabular line-item data from invoices.

    Strategy:
    1. Detect table header row using keyword matching.
    2. Identify column positions from header words.
    3. Parse subsequent rows until a summary keyword is hit.
    4. Fallback: regex-based row extraction from full text.
    """

    # Keywords that indicate table headers (case-insensitive)
    HEADER_KEYWORDS = {
        "description", "item", "product", "service", "details", "particular",
        "qty", "quantity", "units", "amount",
        "price", "rate", "unit price", "unit cost",
        "tax", "vat", "gst",
        "total", "line total", "ext price", "extended",
        "discount", "disc",
        "#", "no", "sr", "sn", "sl",
        # German
        "beschreibung", "menge", "preis", "betrag",
        # French
        "désignation", "quantité", "prix", "montant",
        # Arabic
        "الوصف", "الكمية", "السعر", "المبلغ",
    }

    # Keywords that signal end of line items
    STOP_KEYWORDS = {
        "subtotal", "sub total", "total", "grand total",
        "tax", "vat", "discount", "amount due",
        "payment", "notes", "terms", "bank",
        "thank you", "remittance",
        "zwischensumme", "gesamt",
        "sous-total", "المجموع",
    }

    # Regex for amount-like values
    AMOUNT_RE = re.compile(r"^[\$€£¥]?\s*[\d,]+\.?\d*$")
    NUMBER_RE = re.compile(r"^[\d,]+\.?\d*$")

    def extract_line_items(self, ocr_result: OCRResult) -> list[LineItem]:
        """
        Main entry point. Try structured extraction first,
        then fall back to regex-based parsing.
        """
        items = self._extract_from_words(ocr_result)
        if not items:
            items = self._extract_from_text(ocr_result.full_text)

        # Assign indices
        for i, item in enumerate(items, start=1):
            item.index = i

        logger.info(f"Extracted {len(items)} line item(s)")
        return items

    # ════════════════════════════════════════════════════════════════════
    #  Method 1: Word-position-based extraction
    # ════════════════════════════════════════════════════════════════════

    def _extract_from_words(self, ocr_result: OCRResult) -> list[LineItem]:
        """Use OCR word positions to detect table structure."""
        lines = ocr_result.get_lines()
        if not lines:
            return []

        header_idx, columns = self._find_header_row(lines)
        if header_idx < 0 or not columns:
            return []

        items: list[LineItem] = []
        for line_words in lines[header_idx + 1:]:
            line_text = " ".join(w.text for w in line_words).strip()

            # Stop at summary rows
            if self._is_stop_line(line_text):
                break

            # Skip empty / very short lines
            if len(line_text) < 3:
                continue

            item = self._parse_row_by_columns(line_words, columns)
            if item and (item.description or item.total is not None):
                avg_conf = sum(w.confidence for w in line_words) / max(len(line_words), 1)
                item.confidence = round(avg_conf / 100.0, 2)
                items.append(item)

        return items

    def _find_header_row(
        self, lines: list[list[OCRWord]]
    ) -> tuple[int, dict[str, tuple[int, int]]]:
        """
        Locate the header row and determine column boundaries.
        Returns (line_index, {column_name: (x_start, x_end)}).
        """
        best_idx = -1
        best_score = 0
        best_columns: dict[str, tuple[int, int]] = {}

        for i, line_words in enumerate(lines):
            text_lower = " ".join(w.text.lower() for w in line_words)
            score = sum(1 for kw in self.HEADER_KEYWORDS if kw in text_lower)

            if score > best_score and score >= 2:
                best_score = score
                best_idx = i
                best_columns = self._map_columns(line_words)

        return best_idx, best_columns

    def _map_columns(self, header_words: list[OCRWord]) -> dict[str, tuple[int, int]]:
        """Map detected header words to column categories with x-ranges."""
        columns: dict[str, tuple[int, int]] = {}
        desc_keywords = {"description", "item", "product", "service", "details", "particular", "beschreibung", "désignation", "الوصف"}
        qty_keywords = {"qty", "quantity", "units", "menge", "quantité", "الكمية"}
        price_keywords = {"price", "rate", "unit", "preis", "prix", "السعر"}
        tax_keywords = {"tax", "vat", "gst", "mwst", "tva", "ضريبة"}
        total_keywords = {"total", "amount", "betrag", "montant", "المبلغ", "extended", "ext"}
        disc_keywords = {"discount", "disc", "rabatt", "remise", "خصم"}

        for w in header_words:
            wl = w.text.lower().strip()
            x_range = (w.x, w.x + w.w)
            if wl in desc_keywords:
                columns["description"] = x_range
            elif wl in qty_keywords:
                columns["quantity"] = x_range
            elif wl in price_keywords:
                columns["unit_price"] = x_range
            elif wl in tax_keywords:
                columns["tax"] = x_range
            elif wl in total_keywords:
                columns["total"] = x_range
            elif wl in disc_keywords:
                columns["discount"] = x_range

        return columns

    def _parse_row_by_columns(
        self, words: list[OCRWord], columns: dict[str, tuple[int, int]]
    ) -> Optional[LineItem]:
        """Assign words to columns based on x-coordinate proximity."""
        if not words:
            return None

        assigned: dict[str, list[str]] = {k: [] for k in columns}
        unassigned: list[str] = []

        for w in words:
            center_x = w.x + w.w // 2
            best_col: Optional[str] = None
            best_dist = float("inf")

            for col_name, (cx_start, cx_end) in columns.items():
                col_center = (cx_start + cx_end) // 2
                dist = abs(center_x - col_center)
                if dist < best_dist:
                    best_dist = dist
                    best_col = col_name

            if best_col and best_dist < 400:  # reasonable proximity
                assigned[best_col].append(w.text)
            else:
                unassigned.append(w.text)

        description = " ".join(assigned.get("description", []) or unassigned).strip()
        quantity = self._to_float(" ".join(assigned.get("quantity", [])))
        unit_price = self._to_float(" ".join(assigned.get("unit_price", [])))
        tax = self._to_float(" ".join(assigned.get("tax", [])))
        discount = self._to_float(" ".join(assigned.get("discount", [])))
        total = self._to_float(" ".join(assigned.get("total", [])))

        if not description and total is None:
            return None

        return LineItem(
            description=description,
            quantity=quantity,
            unit_price=unit_price,
            tax=tax,
            discount=discount,
            total=total,
        )

    # ════════════════════════════════════════════════════════════════════
    #  Method 2: Regex-based fallback extraction from raw text
    # ════════════════════════════════════════════════════════════════════

    def _extract_from_text(self, text: str) -> list[LineItem]:
        """
        Regex fallback: look for lines that contain a description
        followed by numbers (qty, price, total).
        """
        items: list[LineItem] = []
        lines = text.split("\n")
        in_table = False

        for line in lines:
            stripped = line.strip()
            if not stripped:
                continue

            lower = stripped.lower()

            # Detect table start
            if not in_table:
                header_matches = sum(1 for kw in self.HEADER_KEYWORDS if kw in lower)
                if header_matches >= 2:
                    in_table = True
                continue

            # Detect table end
            if self._is_stop_line(stripped):
                break

            # Try to parse the line as a line item
            item = self._parse_text_row(stripped)
            if item:
                item.confidence = 0.60  # lower confidence for text-based
                items.append(item)

        return items

    def _parse_text_row(self, line: str) -> Optional[LineItem]:
        """
        Parse a single text line into a LineItem.
        Heuristic: split into tokens, numbers at the end are amounts.
        """
        # Split on 2+ spaces or tabs (common table separators)
        parts = re.split(r"\s{2,}|\t+", line)
        if len(parts) < 2:
            # Try splitting by any whitespace but keep description grouped
            parts = re.split(r"\s+", line)

        if len(parts) < 2:
            return None

        # Identify numeric tokens from the right
        numbers: list[Optional[float]] = []
        desc_parts: list[str] = []
        found_number = False

        for part in reversed(parts):
            cleaned = re.sub(r"[^\d.,\-]", "", part)
            if cleaned and self.NUMBER_RE.match(cleaned) and not found_number or numbers:
                numbers.insert(0, self._to_float(part))
                found_number = True
            else:
                desc_parts.insert(0, part)

        description = " ".join(desc_parts).strip()
        if not description or not numbers:
            return None

        # Assign numbers based on count
        quantity = None
        unit_price = None
        total = None

        if len(numbers) >= 3:
            quantity = numbers[0]
            unit_price = numbers[1]
            total = numbers[-1]
        elif len(numbers) == 2:
            quantity = numbers[0]
            total = numbers[1]
        elif len(numbers) == 1:
            total = numbers[0]

        return LineItem(
            description=description,
            quantity=quantity,
            unit_price=unit_price,
            total=total,
        )

    # ── Utilities ───────────────────────────────────────────────────────

    def _is_stop_line(self, text: str) -> bool:
        lower = text.lower().strip()
        return any(kw in lower for kw in self.STOP_KEYWORDS)

    @staticmethod
    def _to_float(text: str) -> Optional[float]:
        if not text:
            return None
        cleaned = re.sub(r"[^\d.,\-]", "", text.strip())
        if not cleaned:
            return None
        try:
            # Handle European format
            if "," in cleaned and "." in cleaned:
                if cleaned.rindex(",") > cleaned.rindex("."):
                    cleaned = cleaned.replace(".", "").replace(",", ".")
                else:
                    cleaned = cleaned.replace(",", "")
            elif "," in cleaned:
                parts = cleaned.split(",")
                if len(parts) == 2 and len(parts[1]) <= 2:
                    cleaned = cleaned.replace(",", ".")
                else:
                    cleaned = cleaned.replace(",", "")
            return round(float(cleaned), 2)
        except (ValueError, IndexError):
            return None




