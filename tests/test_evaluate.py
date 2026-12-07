"""Unit tests for scripts/generate_eval_set.py and evaluate.py."""

from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image

from app.extractor import ExtractedField, InvoiceExtraction, LineItem
from evaluate import (
    DEFAULT_EVAL_DIR,
    EVALUATED_FIELDS,
    compare_field,
    format_markdown_summary,
    main,
    run_evaluation,
)


def _extraction_from_ground_truth(gt: dict[str, object]) -> InvoiceExtraction:
    """Build an InvoiceExtraction matching a ground_truth.json entry."""
    items = [
        LineItem(
            description=str(item["description"]),
            quantity=item.get("quantity"),  # type: ignore[arg-type]
            unit_price=item.get("unit_price"),  # type: ignore[arg-type]
            total=float(item["total"]),
            confidence=0.96,
        )
        for item in gt["line_items"]  # type: ignore[attr-defined]
    ]
    tax_id_val = gt.get("tax_id")
    return InvoiceExtraction(
        vendor_name=ExtractedField[str](value=gt["vendor_name"], confidence=0.97),  # type: ignore[arg-type]
        invoice_date=ExtractedField[str](value=gt["invoice_date"], confidence=0.96),  # type: ignore[arg-type]
        invoice_number=ExtractedField[str](value=gt["invoice_number"], confidence=0.95),  # type: ignore[arg-type]
        tax_id=ExtractedField[str](
            value=tax_id_val,  # type: ignore[arg-type]
            confidence=0.95 if tax_id_val is not None else 0.0,
        ),
        line_items=ExtractedField[list[LineItem]](value=items, confidence=0.95),
        subtotal=ExtractedField[float](value=gt["subtotal"], confidence=0.96),  # type: ignore[arg-type]
        tax_amount=ExtractedField[float](value=gt["tax_amount"], confidence=0.95),  # type: ignore[arg-type]
        total_amount=ExtractedField[float](value=gt["total_amount"], confidence=0.97),  # type: ignore[arg-type]
    )


class EvalPipelineTests(unittest.TestCase):
    """Tests covering the synthetic eval set and evaluation runner."""

    def test_generated_eval_set_has_15_valid_pngs_and_ground_truth(self) -> None:
        gt_path = DEFAULT_EVAL_DIR / "ground_truth.json"
        self.assertTrue(gt_path.is_file())
        manifest = json.loads(gt_path.read_text(encoding="utf-8"))
        bills = manifest["bills"]
        self.assertEqual(len(bills), 15)
        self.assertEqual(sum(1 for b in bills if b["is_noisy"]), 3)
        self.assertEqual(sum(1 for b in bills if not b["expected_valid"]), 3)

        for entry in bills:
            img_path = DEFAULT_EVAL_DIR / entry["filename"]
            self.assertTrue(img_path.is_file(), msg=f"Missing image: {img_path}")
            with Image.open(img_path) as img:
                self.assertEqual(img.format, "PNG")
                self.assertGreater(img.width, 400)
                self.assertGreater(img.height, 400)

    def test_compare_field_normalization_and_numeric_tolerance(self) -> None:
        self.assertTrue(compare_field("vendor_name", "  Apex   Cloud  ", "apex cloud"))
        self.assertTrue(compare_field("invoice_date", "15/10/2026", "2026-10-15"))
        self.assertTrue(compare_field("invoice_number", "inv-2026-01", "INV-2026-01"))
        self.assertTrue(compare_field("tax_id", None, None))
        self.assertFalse(compare_field("tax_id", "29ABCDE1234F1Z5", None))
        self.assertTrue(compare_field("total_amount", 10.03, 10.01))
        self.assertFalse(compare_field("total_amount", 10.05, 10.01))

    def test_run_evaluation_and_markdown_output_across_15_bills(self) -> None:
        manifest = json.loads((DEFAULT_EVAL_DIR / "ground_truth.json").read_text(encoding="utf-8"))
        gt_by_name = {b["filename"]: b["ground_truth"] for b in manifest["bills"]}

        def fake_extract(bill_path: Path, model: str = "gemini-3.5-flash-lite") -> InvoiceExtraction:
            gt = dict(gt_by_name[Path(bill_path).name])
            # Simulate one slight field extraction miss on eval_01 (wrong invoice_number)
            if Path(bill_path).name == "eval_01_apex_cloud.png":
                gt["invoice_number"] = "WRONG-NUM"
            return _extraction_from_ground_truth(gt)

        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = Path(tmpdir) / "eval_results.json"
            stdout_buf = io.StringIO()
            with (
                patch("evaluate.extract_invoice", side_effect=fake_extract),
                contextlib.redirect_stdout(stdout_buf),
            ):
                exit_code = main(["--output", str(out_path)])

            self.assertEqual(exit_code, 0)
            self.assertTrue(out_path.is_file())
            saved = json.loads(out_path.read_text(encoding="utf-8"))

            summary = saved["summary"]
            self.assertEqual(summary["total_bills"], 15)
            self.assertEqual(summary["auto_approved_count"], 12)
            self.assertAlmostEqual(summary["auto_approval_rate"], 12 / 15, places=4)
            self.assertEqual(summary["expected_invalid_count"], 3)
            self.assertEqual(summary["caught_invalid_count"], 3)
            self.assertEqual(summary["validation_catch_rate"], 1.0)
            self.assertGreaterEqual(summary["average_latency_seconds"], 0.0)

            per_field = summary["per_field_accuracy"]
            self.assertEqual(per_field["invoice_number"]["correct"], 14)
            self.assertEqual(per_field["vendor_name"]["correct"], 15)

            md = stdout_buf.getvalue()
            for field_name in EVALUATED_FIELDS:
                self.assertIn(field_name, md)
            self.assertIn("Auto-Approval Rate", md)
            self.assertIn("Validation Catch Rate", md)
            self.assertIn("Average Latency / Bill", md)

    def test_run_evaluation_handles_extraction_error_gracefully(self) -> None:
        def failing_extract(bill_path: Path, model: str = "gemini-3.5-flash-lite") -> InvoiceExtraction:
            if Path(bill_path).name == "eval_02_bharat_hardware.png":
                raise RuntimeError("503 UNAVAILABLE")
            manifest = json.loads((DEFAULT_EVAL_DIR / "ground_truth.json").read_text(encoding="utf-8"))
            gt = next(b["ground_truth"] for b in manifest["bills"] if b["filename"] == Path(bill_path).name)
            return _extraction_from_ground_truth(gt)

        with patch("evaluate.extract_invoice", side_effect=failing_extract):
            report = run_evaluation(eval_dir=DEFAULT_EVAL_DIR, output_path=None, limit=3)

        self.assertEqual(report["summary"]["total_bills"], 3)
        self.assertEqual(report["results"][1]["validation_status"], "ERROR")
        self.assertIn("503 UNAVAILABLE", report["results"][1]["error"])
        md = format_markdown_summary(report)
        self.assertIn("N/A (0 invalid bills)", md)


if __name__ == "__main__":
    unittest.main()
