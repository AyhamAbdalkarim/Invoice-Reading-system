"""
Learnable template management for vendor-specific extraction rules.

When human corrections are applied, the system refines vendor templates
so future invoices from the same vendor are extracted more accurately.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

from app.config import settings
from app.models.database import db
from app.models.schemas import InvoiceData
from app.utils.logger import logger


class TemplateStore:
    """
    Manages the learning loop:
    1. After extraction → store vendor patterns.
    2. After human correction → update patterns with corrected data.
    3. Before extraction → check for matching template.
    """

    def apply_corrections(self) -> int:
        """
        Process all unapplied human corrections and update
        vendor templates accordingly.

        Returns number of corrections applied.
        """
        corrections = db.get_unapplied_corrections()
        applied = 0

        for corr in corrections:
            try:
                corrected = corr["corrected"]
                vendor_name = corrected.get("vendor", "")

                if not vendor_name:
                    db.mark_correction_applied(corr["id"])
                    continue

                # Build refined patterns from the correction
                original = corr["original"]
                patterns: dict[str, str] = {}
                field_hints: dict[str, Any] = {}

                for field in [
                    "invoice_number", "invoice_date", "due_date",
                    "subtotal", "tax", "total", "currency",
                ]:
                    corrected_val = corrected.get(field, "")
                    original_val = original.get(field, "")
                    if corrected_val and corrected_val != original_val:
                        field_hints[field] = {
                            "corrected_from": original_val,
                            "corrected_to": corrected_val,
                            "source": "human_correction",
                            "confidence": 1.0,
                        }

                db.save_vendor_template(vendor_name, patterns, field_hints)
                db.mark_correction_applied(corr["id"])
                applied += 1
                logger.info(
                    f"Applied correction #{corr['id']} for vendor '{vendor_name}'"
                )

            except Exception as e:
                logger.error(f"Failed to apply correction #{corr['id']}: {e}")

        if applied:
            logger.info(f"Applied {applied} correction(s) to vendor templates")

        return applied

    def export_templates(self, output_dir: Optional[Path] = None) -> Path:
        """Export all vendor templates as JSON files."""
        output_dir = output_dir or settings.TEMPLATE_DIR
        output_dir.mkdir(parents=True, exist_ok=True)

        vendor_names = db.get_all_vendor_names()
        for vname in vendor_names:
            template = db.get_vendor_template(vname)
            if template:
                safe_name = "".join(
                    c if c.isalnum() or c in " _-" else "_" for c in vname
                ).strip()
                file_path = output_dir / f"{safe_name}.json"
                file_path.write_text(
                    json.dumps(template, indent=2, ensure_ascii=False),
                    encoding="utf-8",
                )

        logger.info(f"Exported {len(vendor_names)} vendor template(s) to {output_dir}")
        return output_dir

    def get_template_stats(self) -> dict[str, Any]:
        """Return statistics about stored templates."""
        vendors = db.get_all_vendor_names()
        templates = []
        for vname in vendors:
            t = db.get_vendor_template(vname)
            if t:
                templates.append({
                    "vendor": vname,
                    "sample_count": t.get("sample_count", 0),
                    "pattern_count": len(t.get("patterns", {})),
                })

        return {
            "total_vendors": len(vendors),
            "templates": templates,
            "unapplied_corrections": len(db.get_unapplied_corrections()),
        }




