"""
Confidence scoring module.

Computes per-field and overall confidence scores for an extraction,
flags low-confidence results, and logs them for human review.
"""

from __future__ import annotations

from app.config import settings
from app.models.schemas import (
    ConfidenceReport,
    FieldConfidence,
    InvoiceData,
    LineItem,
)
from app.utils.logger import logger, low_confidence_logger


class ConfidenceScorer:
    """
    Calculates extraction confidence and flags uncertain results.
    """

    # Weights for overall score calculation
    FIELD_WEIGHTS = {
        "vendor": 1.0,
        "invoice_number": 1.5,
        "invoice_date": 1.2,
        "total": 2.0,
        "subtotal": 0.8,
        "tax": 0.8,
        "currency": 0.5,
        "due_date": 0.6,
        "purchase_order": 0.3,
        "line_items": 1.5,
    }

    def score(
        self,
        data: InvoiceData,
        field_confidences: dict[str, FieldConfidence],
        ocr_confidence: float,
    ) -> ConfidenceReport:
        """
        Generate a comprehensive confidence report.

        Args:
            data: The extracted invoice data.
            field_confidences: Per-field confidence from extractors.
            ocr_confidence: Mean OCR confidence (0-100).

        Returns:
            ConfidenceReport with overall score and per-field details.
        """
        report = ConfidenceReport()
        report.fields = dict(field_confidences)

        # Add line items confidence
        if data.line_items:
            avg_li = sum(li.confidence for li in data.line_items) / len(data.line_items)
            report.fields["line_items"] = FieldConfidence(
                value=f"{len(data.line_items)} items",
                confidence=avg_li,
                source="table_parser",
            )
        else:
            report.fields["line_items"] = FieldConfidence(
                value="none", confidence=0.0, source="table_parser"
            )

        # Compute weighted overall score
        total_weight = 0.0
        weighted_sum = 0.0

        for field_name, weight in self.FIELD_WEIGHTS.items():
            fc = report.fields.get(field_name)
            if fc:
                weighted_sum += fc.confidence * weight
                total_weight += weight

        # Factor in OCR quality (normalized 0-1)
        ocr_factor = min(ocr_confidence / 100.0, 1.0)
        raw_score = (weighted_sum / total_weight) if total_weight > 0 else 0.0
        report.overall = round(raw_score * 0.8 + ocr_factor * 0.2, 3)

        # Identify low-confidence fields
        for field_name, fc in report.fields.items():
            if fc.confidence < settings.CONFIDENCE_THRESHOLD and fc.value:
                report.low_confidence_fields.append(field_name)

        return report

    def log_low_confidence(
        self, filename: str, report: ConfidenceReport
    ) -> list[str]:
        """
        Log low-confidence fields for human review.
        Returns list of warning messages.
        """
        warnings: list[str] = []

        if report.overall < settings.CONFIDENCE_THRESHOLD:
            msg = (
                f"LOW OVERALL CONFIDENCE: {filename} — "
                f"score={report.overall:.2f} (threshold={settings.CONFIDENCE_THRESHOLD})"
            )
            low_confidence_logger.warning(msg)
            warnings.append(msg)

        for field_name in report.low_confidence_fields:
            fc = report.fields[field_name]
            msg = (
                f"LOW FIELD CONFIDENCE: {filename} — "
                f"{field_name}='{fc.value}' conf={fc.confidence:.2f} src={fc.source}"
            )
            low_confidence_logger.warning(msg)
            warnings.append(msg)

        if warnings:
            logger.warning(
                f"{filename}: {len(warnings)} low-confidence warning(s)"
            )

        return warnings




