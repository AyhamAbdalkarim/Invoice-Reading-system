"""
Tests for the Invoice Read System API.

Run with:  pytest tests/ -v
"""

from __future__ import annotations

import io
import json
from pathlib import Path
from unittest.mock import patch, MagicMock

import pytest
from fastapi.testclient import TestClient

from app.main import app


client = TestClient(app)


# ════════════════════════════════════════════════════════════════════════
#  Health check
# ════════════════════════════════════════════════════════════════════════

class TestHealth:
    def test_health_returns_200(self):
        response = client.get("/api/v1/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "healthy"
        assert "version" in data

    def test_health_has_service_info(self):
        response = client.get("/api/v1/health")
        data = response.json()
        assert "tesseract_available" in data
        assert "llm_available" in data


# ════════════════════════════════════════════════════════════════════════
#  Upload validation
# ════════════════════════════════════════════════════════════════════════

class TestUploadValidation:
    def test_reject_unsupported_format(self):
        fake_file = io.BytesIO(b"not a real file")
        response = client.post(
            "/api/v1/extract",
            files={"file": ("test.txt", fake_file, "text/plain")},
        )
        assert response.status_code == 400
        assert "Unsupported" in response.json()["detail"]

    def test_reject_no_file(self):
        response = client.post("/api/v1/extract")
        assert response.status_code == 422


# ════════════════════════════════════════════════════════════════════════
#  Regex parser unit tests
# ════════════════════════════════════════════════════════════════════════

class TestRegexParser:
    def setup_method(self):
        from app.parser.regex_parser import RegexParser
        self.parser = RegexParser()

    def test_extract_invoice_number(self):
        text = "Invoice #INV-2024-001\nDate: 2024-01-15"
        result = self.parser.extract_all(text)
        assert result["invoice_number"].value == "INV-2024-001"
        assert result["invoice_number"].confidence > 0.5

    def test_extract_total(self):
        text = "Subtotal: $1,234.56\nTax: $123.46\nTotal: $1,358.02"
        result = self.parser.extract_all(text)
        assert result["subtotal"].value == 1234.56
        assert result["tax"].value == 123.46
        assert result["total"].value == 1358.02

    def test_extract_dates(self):
        text = "Invoice Date: 2024-01-15\nDue Date: 2024-02-15"
        result = self.parser.extract_all(text)
        assert "2024-01-15" in str(result["invoice_date"].value)
        assert "2024-02-15" in str(result["due_date"].value)

    def test_extract_currency(self):
        text = "Currency: USD\nTotal: $500.00"
        result = self.parser.extract_all(text)
        assert result["currency"].value == "USD"

    def test_extract_email(self):
        text = "Contact: billing@company.com"
        result = self.parser.extract_all(text)
        assert result["vendor_email"].value == "billing@company.com"

    def test_extract_european_amounts(self):
        text = "Total: 1.234,56 EUR"
        result = self.parser.extract_all(text)
        # should be able to find the total
        assert result["total"].value is not None

    def test_german_invoice_number(self):
        text = "Rechnungsnummer: RE-2024-4567"
        result = self.parser.extract_all(text)
        assert result["invoice_number"].value == "RE-2024-4567"


# ════════════════════════════════════════════════════════════════════════
#  NLP parser tests
# ════════════════════════════════════════════════════════════════════════

class TestNLPParser:
    def setup_method(self):
        from app.parser.nlp_parser import NLPParser
        self.parser = NLPParser()

    def test_extract_vendor_name(self):
        text = "Acme Corporation\n123 Business St\nNew York, NY 10001\n\nInvoice #12345"
        fc, info = self.parser.extract_vendor_info(text)
        assert "Acme" in fc.value

    def test_detect_english(self):
        text = "Invoice Total Amount Due Payment Tax Subtotal"
        lang = self.parser.detect_document_language(text)
        assert lang == "en"

    def test_detect_german(self):
        text = "Rechnung Betrag Datum Gesamt Steuer Zahlung Menge"
        lang = self.parser.detect_document_language(text)
        assert lang == "de"

    def test_extract_payment_iban(self):
        text = "Payment Details\nIBAN: DE89370400440532013000\nBIC: COBADEFFXXX"
        info = self.parser.extract_payment_info(text)
        assert "DE89" in info.iban


# ════════════════════════════════════════════════════════════════════════
#  Confidence scoring tests
# ════════════════════════════════════════════════════════════════════════

class TestConfidenceScoring:
    def test_high_confidence_report(self):
        from app.intelligence.confidence import ConfidenceScorer
        from app.models.schemas import InvoiceData, FieldConfidence

        scorer = ConfidenceScorer()
        data = InvoiceData(
            vendor="Test Corp",
            invoice_number="INV-001",
            total=100.0,
        )
        fields = {
            "vendor": FieldConfidence(value="Test Corp", confidence=0.9, source="nlp"),
            "invoice_number": FieldConfidence(value="INV-001", confidence=0.85, source="regex"),
            "total": FieldConfidence(value=100.0, confidence=0.90, source="regex"),
        }
        report = scorer.score(data, fields, ocr_confidence=85.0)
        assert report.overall > 0.5

    def test_low_confidence_flagged(self):
        from app.intelligence.confidence import ConfidenceScorer
        from app.models.schemas import InvoiceData, FieldConfidence

        scorer = ConfidenceScorer()
        data = InvoiceData(vendor="?", invoice_number="?")
        fields = {
            "vendor": FieldConfidence(value="?", confidence=0.2, source="nlp"),
            "invoice_number": FieldConfidence(value="?", confidence=0.3, source="regex"),
        }
        report = scorer.score(data, fields, ocr_confidence=40.0)
        assert len(report.low_confidence_fields) > 0


# ════════════════════════════════════════════════════════════════════════
#  Correction endpoint tests
# ════════════════════════════════════════════════════════════════════════

class TestCorrections:
    def test_submit_correction(self):
        payload = {
            "filename": "test_invoice.pdf",
            "corrected_data": {
                "vendor": "Corrected Vendor Inc.",
                "invoice_number": "CORR-001",
                "invoice_date": "2024-01-01",
                "due_date": "2024-02-01",
                "currency": "USD",
                "total": 999.99,
            },
            "notes": "Fixed vendor name",
        }
        response = client.post("/api/v1/correct", json=payload)
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "saved"


# ════════════════════════════════════════════════════════════════════════
#  Template stats
# ════════════════════════════════════════════════════════════════════════

class TestTemplates:
    def test_template_stats_endpoint(self):
        response = client.get("/api/v1/templates/stats")
        assert response.status_code == 200
        data = response.json()
        assert "total_vendors" in data

    def test_apply_corrections_endpoint(self):
        response = client.post("/api/v1/templates/apply-corrections")
        assert response.status_code == 200




