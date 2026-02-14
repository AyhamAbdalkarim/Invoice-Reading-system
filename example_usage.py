"""
Example usage of the Invoice Read System.

Demonstrates:
1. Sending an invoice via the API
2. Receiving structured JSON output
3. Submitting a human correction
4. Programmatic extraction without the API

Prerequisites:
    pip install -r requirements.txt
    # Ensure Tesseract OCR is installed on your system

Start the server first:
    python run.py
"""

import json
import sys
from pathlib import Path

import requests

API_BASE = "http://localhost:8000/api/v1"


def example_api_extraction(file_path: str):
    """
    Example 1: Extract invoice data via the REST API.
    """
    print("=" * 60)
    print(f"  Extracting: {file_path}")
    print("=" * 60)

    with open(file_path, "rb") as f:
        response = requests.post(
            f"{API_BASE}/extract",
            files={"file": (Path(file_path).name, f)},
        )

    if response.status_code != 200:
        print(f"Error {response.status_code}: {response.text}")
        return

    result = response.json()

    # Pretty-print the structured output
    print(f"\nStatus: {result['status']}")
    print(f"Pages:  {result['pages_processed']}")
    print(f"Time:   {result['processing_time_seconds']}s")
    print(f"\n{'─' * 40}")
    print("EXTRACTED DATA:")
    print(f"{'─' * 40}")

    data = result["data"]
    print(f"  Vendor:         {data['vendor']}")
    print(f"  Invoice #:      {data['invoice_number']}")
    print(f"  Invoice Date:   {data['invoice_date']}")
    print(f"  Due Date:       {data['due_date']}")
    print(f"  Currency:       {data['currency']}")
    print(f"  Subtotal:       {data['subtotal']}")
    print(f"  Tax:            {data['tax']}")
    print(f"  Discount:       {data['discount']}")
    print(f"  Total:          {data['total']}")

    if data["line_items"]:
        print(f"\n  Line Items ({len(data['line_items'])}):")
        for item in data["line_items"]:
            print(f"    [{item['index']}] {item['description']}")
            print(f"        Qty: {item['quantity']}  Price: {item['unit_price']}  Total: {item['total']}")

    if data.get("vendor_info"):
        vi = data["vendor_info"]
        if vi.get("email"):
            print(f"\n  Vendor Email:   {vi['email']}")
        if vi.get("phone"):
            print(f"  Vendor Phone:   {vi['phone']}")
        if vi.get("address"):
            print(f"  Vendor Address: {vi['address']}")

    # Confidence report
    conf = result.get("confidence", {})
    print(f"\n{'─' * 40}")
    print(f"CONFIDENCE: {conf.get('overall', 0):.1%}")
    if conf.get("low_confidence_fields"):
        print(f"  ⚠ Low confidence: {', '.join(conf['low_confidence_fields'])}")

    if result.get("warnings"):
        print(f"\nWarnings:")
        for w in result["warnings"]:
            print(f"  - {w}")

    # Save full JSON output
    output_file = Path(file_path).stem + "_result.json"
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(f"\nFull result saved to: {output_file}")

    return result


def example_submit_correction(filename: str):
    """
    Example 2: Submit a human correction.
    """
    print("\n" + "=" * 60)
    print("  Submitting correction")
    print("=" * 60)

    correction = {
        "filename": filename,
        "corrected_data": {
            "vendor": "Acme Corporation",
            "invoice_number": "INV-2024-001",
            "invoice_date": "2024-01-15",
            "due_date": "2024-02-15",
            "currency": "USD",
            "subtotal": 1000.00,
            "tax": 100.00,
            "total": 1100.00,
            "line_items": [
                {
                    "index": 1,
                    "description": "Web Development Services",
                    "quantity": 10,
                    "unit_price": 100.00,
                    "total": 1000.00,
                }
            ],
        },
        "notes": "Corrected vendor name and line item details",
    }

    response = requests.post(f"{API_BASE}/correct", json=correction)
    print(f"Response: {response.json()}")


def example_programmatic_extraction(file_path: str):
    """
    Example 3: Use the extraction engine directly (no API server needed).
    """
    print("\n" + "=" * 60)
    print(f"  Programmatic extraction: {file_path}")
    print("=" * 60)

    from app.parser.extractor import InvoiceExtractor

    extractor = InvoiceExtractor()
    result = extractor.extract(Path(file_path))

    print(f"\nStatus: {result.status.value}")
    print(f"Vendor: {result.data.vendor}")
    print(f"Invoice #: {result.data.invoice_number}")
    print(f"Total: {result.data.total}")
    print(f"Confidence: {result.confidence.overall:.1%}")
    print(f"Line items: {len(result.data.line_items)}")

    # Get the structured dict
    output = result.data.model_dump(exclude={"raw_text"})
    print(f"\nJSON output:")
    print(json.dumps(output, indent=2, ensure_ascii=False))


def example_health_check():
    """Check if the API is running."""
    try:
        response = requests.get(f"{API_BASE}/health", timeout=5)
        data = response.json()
        print(f"API Status:    {data['status']}")
        print(f"Version:       {data['version']}")
        print(f"Tesseract:     {'✓' if data['tesseract_available'] else '✗'}")
        print(f"LLM:           {'✓' if data['llm_available'] else '✗'}")
        return True
    except requests.ConnectionError:
        print("API is not running. Start it with: python run.py")
        return False


if __name__ == "__main__":
    print("""
    ╔══════════════════════════════════════════════════════╗
    ║      Invoice Read System — Example Usage            ║
    ╚══════════════════════════════════════════════════════╝
    """)

    if len(sys.argv) > 1:
        invoice_file = sys.argv[1]

        # Try API first
        if example_health_check():
            print()
            result = example_api_extraction(invoice_file)
            if result:
                example_submit_correction(Path(invoice_file).name)
        else:
            # Fall back to programmatic extraction
            print("\nUsing programmatic extraction instead...\n")
            example_programmatic_extraction(invoice_file)
    else:
        print("Usage:")
        print("  python example_usage.py <invoice_file>")
        print()
        print("Examples:")
        print("  python example_usage.py invoice.pdf")
        print("  python example_usage.py receipt.jpg")
        print("  python example_usage.py scan.png")
        print()
        print("API Endpoints (when server is running):")
        print("  POST /api/v1/extract        — Upload & extract invoice")
        print("  POST /api/v1/correct        — Submit human correction")
        print("  GET  /api/v1/health         — Health check")
        print("  GET  /api/v1/templates/stats — Vendor template stats")
        print()
        print("Start the server:")
        print("  python run.py")
        print()

        # Check health if server is running
        print("Checking API status...")
        example_health_check()




