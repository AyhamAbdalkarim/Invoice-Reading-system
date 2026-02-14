"""
Pydantic models for request/response schemas and internal data structures.
"""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, Field


# ════════════════════════════════════════════════════════════════════════════
#  Enums
# ════════════════════════════════════════════════════════════════════════════

class ProcessingStatus(str, Enum):
    SUCCESS = "success"
    PARTIAL = "partial"
    FAILED = "failed"


# ════════════════════════════════════════════════════════════════════════════
#  Core data models
# ════════════════════════════════════════════════════════════════════════════

class FieldConfidence(BaseModel):
    """Wraps a value with its extraction confidence score."""
    value: Any = None
    confidence: float = Field(0.0, ge=0.0, le=1.0)
    source: str = ""  # "regex", "nlp", "llm", "template"


class LineItem(BaseModel):
    """A single line item on the invoice."""
    index: int = 0
    description: str = ""
    quantity: Optional[float] = None
    unit_price: Optional[float] = None
    tax: Optional[float] = None
    discount: Optional[float] = None
    total: Optional[float] = None
    confidence: float = Field(0.0, ge=0.0, le=1.0)


class VendorInfo(BaseModel):
    """Vendor / company information."""
    name: str = ""
    address: str = ""
    phone: str = ""
    email: str = ""
    tax_id: str = ""
    website: str = ""


class PaymentInfo(BaseModel):
    """Payment method / bank information."""
    method: str = ""
    bank_name: str = ""
    account_number: str = ""
    iban: str = ""
    swift_bic: str = ""
    routing_number: str = ""


# ════════════════════════════════════════════════════════════════════════════
#  Invoice extraction result
# ════════════════════════════════════════════════════════════════════════════

class InvoiceData(BaseModel):
    """The structured data extracted from an invoice."""
    vendor: str = ""
    vendor_info: VendorInfo = Field(default_factory=VendorInfo)
    invoice_number: str = ""
    invoice_date: str = ""
    due_date: str = ""
    purchase_order: str = ""
    currency: str = ""
    subtotal: Optional[float] = None
    tax: Optional[float] = None
    discount: Optional[float] = None
    total: Optional[float] = None
    line_items: list[LineItem] = Field(default_factory=list)
    payment_info: PaymentInfo = Field(default_factory=PaymentInfo)
    notes: str = ""
    raw_text: str = ""


class ConfidenceReport(BaseModel):
    """Per-field confidence scores."""
    overall: float = 0.0
    fields: dict[str, FieldConfidence] = Field(default_factory=dict)
    low_confidence_fields: list[str] = Field(default_factory=list)


# ════════════════════════════════════════════════════════════════════════════
#  API response models
# ════════════════════════════════════════════════════════════════════════════

class ExtractionResponse(BaseModel):
    """Full API response after processing an invoice."""
    status: ProcessingStatus = ProcessingStatus.SUCCESS
    message: str = ""
    filename: str = ""
    pages_processed: int = 0
    processing_time_seconds: float = 0.0
    data: InvoiceData = Field(default_factory=InvoiceData)
    confidence: ConfidenceReport = Field(default_factory=ConfidenceReport)
    warnings: list[str] = Field(default_factory=list)
    timestamp: str = Field(default_factory=lambda: datetime.utcnow().isoformat())


class CorrectionRequest(BaseModel):
    """Human correction payload for re-training."""
    filename: str
    corrected_data: InvoiceData
    notes: str = ""


class CorrectionResponse(BaseModel):
    status: str = "saved"
    message: str = ""


class HealthResponse(BaseModel):
    status: str = "healthy"
    version: str = ""
    tesseract_available: bool = False
    llm_available: bool = False
    ollama_available: bool = False
    ollama_model: str = ""


