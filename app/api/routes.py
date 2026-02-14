"""
FastAPI route definitions for the Invoice Read System.

Endpoints:
- POST /extract   — Upload invoice → AI reads it → returns JSON
- GET  /results   — List all saved JSON results
- GET  /results/{name} — Get a specific JSON result
- GET  /health    — Health check (AI model + Tesseract status)
"""

from __future__ import annotations

import json
from pathlib import Path

from fastapi import APIRouter, File, HTTPException, UploadFile
from fastapi.responses import JSONResponse

from app import __version__
from app.config import settings
from app.ocr.engine import OCREngine
from app.parser.extractor import InvoiceExtractor
from app.utils.file_handler import FileHandler
from app.utils.logger import logger

router = APIRouter()

# ── Shared instances ────────────────────────────────────────────────────
extractor = InvoiceExtractor()


# ════════════════════════════════════════════════════════════════════════
#  POST /extract — Upload and extract invoice data
# ════════════════════════════════════════════════════════════════════════

@router.post("/extract")
async def extract_invoice(file: UploadFile = File(...)):
    """
    Upload an invoice image or PDF.
    AI reads it and returns clean JSON with all extracted data.
    The JSON is also saved to the results/ folder.
    """
    logger.info(f"Received upload: {file.filename} ({file.content_type})")

    try:
        saved_path = await FileHandler.save_upload(file)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    try:
        result = extractor.extract(saved_path)
        return JSONResponse(content=result)
    except Exception as e:
        logger.error(f"Extraction failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Extraction failed: {str(e)}")


# ════════════════════════════════════════════════════════════════════════
#  GET /results — List all saved JSON results
# ════════════════════════════════════════════════════════════════════════

@router.get("/results")
async def list_results():
    """List all JSON result files."""
    results_dir = settings.RESULTS_DIR
    if not results_dir.exists():
        return {"results": []}

    files = sorted(results_dir.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    result_list = []
    for f in files:
        try:
            data = json.loads(f.read_text(encoding="utf-8"))
            meta = data.get("_meta", {})
            result_list.append({
                "filename": f.name,
                "source_file": meta.get("source_file", ""),
                "ai_model": meta.get("ai_model", ""),
                "extracted_at": meta.get("extracted_at", ""),
                "vendor": data.get("vendor_name", ""),
                "total": data.get("grand_total"),
            })
        except Exception:
            result_list.append({"filename": f.name, "error": "Could not read"})

    return {"results": result_list}


# ════════════════════════════════════════════════════════════════════════
#  GET /results/{name} — Get a specific JSON result
# ════════════════════════════════════════════════════════════════════════

@router.get("/results/{name}")
async def get_result(name: str):
    """Get a specific saved JSON result."""
    json_path = settings.RESULTS_DIR / name
    if not json_path.exists() or not json_path.suffix == ".json":
        raise HTTPException(status_code=404, detail="Result not found")

    try:
        data = json.loads(json_path.read_text(encoding="utf-8"))
        return JSONResponse(content=data)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error reading result: {e}")


# ════════════════════════════════════════════════════════════════════════
#  GET /health — System health check
# ════════════════════════════════════════════════════════════════════════

@router.get("/health")
async def health_check():
    """Check system health — AI model + Tesseract status."""
    ollama_ok = extractor.vision_parser.is_available()
    tesseract_ok = False
    try:
        tesseract_ok = OCREngine.is_tesseract_available()
    except Exception:
        pass

    return {
        "status": "healthy",
        "version": __version__,
        "ai_available": ollama_ok,
        "ai_model": extractor.vision_parser.model if ollama_ok else "",
        "tesseract_available": tesseract_ok,
    }
