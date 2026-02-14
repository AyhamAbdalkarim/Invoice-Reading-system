# ════════════════════════════════════════════════════════════════
#  Invoice Read System — Production Docker Image
# ════════════════════════════════════════════════════════════════

FROM python:3.11-slim

# ── System dependencies (Tesseract OCR + Poppler for PDF) ─────
RUN apt-get update && apt-get install -y --no-install-recommends \
    tesseract-ocr \
    tesseract-ocr-eng \
    tesseract-ocr-ara \
    tesseract-ocr-fra \
    tesseract-ocr-deu \
    tesseract-ocr-spa \
    poppler-utils \
    libgl1-mesa-glx \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# ── Working directory ─────────────────────────────────────────
WORKDIR /app

# ── Python dependencies ──────────────────────────────────────
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# ── Application code ─────────────────────────────────────────
COPY . .

# ── Create required directories ──────────────────────────────
RUN mkdir -p uploads logs templates corrections

# ── Expose port ──────────────────────────────────────────────
EXPOSE 8000

# ── Health check ─────────────────────────────────────────────
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/api/v1/health')" || exit 1

# ── Run ──────────────────────────────────────────────────────
CMD ["python", "run.py", "--host", "0.0.0.0", "--port", "8000"]




