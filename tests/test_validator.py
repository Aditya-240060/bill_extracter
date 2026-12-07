"""Unit tests for app.validator."""

from __future__ import annotations

import contextlib
from datetime import date, timedelta
import io
import json
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch

from app.extractor import ExtractedField, InvoiceExtraction, LineItem
from app.validator import ValidationResult, main, validate_invoice

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REFERENCE_TODAY = date(2026, 12, 7)


def _make_valid_extraction(**overrides: object) -> InvoiceExtraction:
    """Build a valid InvoiceExtraction baseline that passes all checks."""
    data: dict[str, object] = {
        "vendor_name": ExtractedField[str](value="Acme Supplies Pvt Ltd", confidence=0.96),
        "invoice_date": ExtractedField[str](value="2026-12-01", confidence=0.95),
        "invoice_number": ExtractedField[str](value="INV-2026-001", confidence=0.94),
        "tax_id": ExtractedField[str](value="29ABCDE1234F1Z5", confidence=0.93),
        "line_items": ExtractedField[list[LineItem]](
            value=[
                LineItem(
                    description="Widget A",
                    quantity=2.0,
                    unit_price=50.0,
                    total=100.0,
                    confidence=0.92,
                ),
                LineItem(
                    description="Service B",
                    quantity=1.0,
                    unit_price=50.0,
                    total=50.0,
                    confidence=0.91,
                ),
            ],
            confidence=0.92,
        ),
        "subtotal": ExtractedField[float](value=150.0, confidence=0.95),
        "tax_amount": ExtractedField[float](value=27.0, confidence=0.94),
        "total_amount": ExtractedField[float](value=177.0, confidence=0.97),
    }
    data.update(overrides)
    return InvoiceExtraction(**data)  # type: ignore[arg-type]


class ValidateInvoiceTests(unittest.TestCase):
    """Test cases for validate_invoice and CLI execution."""

    def test_valid_bill_with_gstin_approved(self) -> None:
        extraction = _make_valid_extraction()
        result = validate_invoice(extraction, today=REFERENCE_TODAY)

        self.assertIsInstance(result, ValidationResult)
        self.assertEqual(result.status, "APPROVED")
        self.assertEqual(result.errors, [])
        self.assertEqual(result.low_confidence_fields, [])

    def test_valid_bill_with_standard_alphanumeric_tax_ids_and_absent_optional_fields(
        self,
    ) -> None:
        for tax_id in ("12-3456789", "DE123456789", "ABCDE1234F", "TX987654"):
            with self.subTest(tax_id=tax_id):
                extraction = _make_valid_extraction(
                    tax_id=ExtractedField[str](value=tax_id, confidence=0.90)
                )
                result = validate_invoice(extraction, today=REFERENCE_TODAY)
                self.assertEqual(result.status, "APPROVED", msg=result.errors)

        # Absent optional fields (tax_id, invoice_number, tax_amount, line_items) with 0.0 confidence
        summary_bill = _make_valid_extraction(
            invoice_number=ExtractedField[str](value=None, confidence=0.0),
            tax_id=ExtractedField[str](value=None, confidence=0.0),
            line_items=ExtractedField[list[LineItem]](value=[], confidence=0.0),
            subtotal=ExtractedField[float](value=100.0, confidence=0.95),
            tax_amount=ExtractedField[float](value=None, confidence=0.0),
            total_amount=ExtractedField[float](value=100.0, confidence=0.95),
        )
        result = validate_invoice(summary_bill, today=REFERENCE_TODAY)
        self.assertEqual(result.status, "APPROVED")
        self.assertEqual(result.errors, [])
        self.assertEqual(result.low_confidence_fields, [])

    def test_valid_alternative_date_formats_and_today_boundary(self) -> None:
        for raw_date in (
            REFERENCE_TODAY.isoformat(),
            "2026/10/26",
            "25/12/2025",
            "Oct 26, 2026",
            "07 Dec 2026",
        ):
            with self.subTest(raw_date=raw_date):
                extraction = _make_valid_extraction(
                    invoice_date=ExtractedField[str](value=raw_date, confidence=0.95)
                )
                result = validate_invoice(extraction, today=REFERENCE_TODAY)
                self.assertEqual(result.status, "APPROVED", msg=result.errors)

    def test_math_tolerance_boundary(self) -> None:
        # Exact 0.02 difference (including 10.03 - 10.01 float precision trap) should pass.
        extraction = _make_valid_extraction(
            line_items=ExtractedField[list[LineItem]](
                value=[LineItem(description="Item", total=10.01, confidence=0.95)],
                confidence=0.95,
            ),
            subtotal=ExtractedField[float](value=10.03, confidence=0.95),
            tax_amount=ExtractedField[float](value=1.00, confidence=0.95),
            total_amount=ExtractedField[float](value=11.05, confidence=0.95),
        )
        result = validate_invoice(extraction, today=REFERENCE_TODAY)
        self.assertEqual(result.status, "APPROVED", msg=result.errors)

    def test_math_line_items_mismatch_fails(self) -> None:
        extraction = _make_valid_extraction(
            subtotal=ExtractedField[float](value=150.03, confidence=0.95),
            tax_amount=ExtractedField[float](value=27.0, confidence=0.95),
            total_amount=ExtractedField[float](value=177.03, confidence=0.95),
        )
        result = validate_invoice(extraction, today=REFERENCE_TODAY)
        self.assertEqual(result.status, "NEEDS_REVIEW")
        self.assertTrue(any("line items" in err.lower() for err in result.errors))

    def test_math_subtotal_plus_tax_mismatch_fails(self) -> None:
        extraction = _make_valid_extraction(
            total_amount=ExtractedField[float](value=177.05, confidence=0.95),
        )
        result = validate_invoice(extraction, today=REFERENCE_TODAY)
        self.assertEqual(result.status, "NEEDS_REVIEW")
        self.assertTrue(any("subtotal" in err.lower() and "total_amount" in err.lower() for err in result.errors))

    def test_math_missing_line_item_total_fails(self) -> None:
        extraction = _make_valid_extraction(
            line_items=ExtractedField[list[LineItem]](
                value=[LineItem(description="Incomplete Item", total=None, confidence=0.95)],
                confidence=0.95,
            )
        )
        result = validate_invoice(extraction, today=REFERENCE_TODAY)
        self.assertEqual(result.status, "NEEDS_REVIEW")
        self.assertTrue(any("missing a total" in err.lower() for err in result.errors))

    def test_invalid_and_future_dates_fail(self) -> None:
        for bad_date in ("not-a-date", "2026-02-30", "2026-13-01"):
            with self.subTest(bad_date=bad_date):
                extraction = _make_valid_extraction(
                    invoice_date=ExtractedField[str](value=bad_date, confidence=0.95)
                )
                result = validate_invoice(extraction, today=REFERENCE_TODAY)
                self.assertEqual(result.status, "NEEDS_REVIEW")
                self.assertTrue(any("invoice_date" in err for err in result.errors))

        future_date = (REFERENCE_TODAY + timedelta(days=1)).isoformat()
        future_extraction = _make_valid_extraction(
            invoice_date=ExtractedField[str](value=future_date, confidence=0.95)
        )
        future_result = validate_invoice(future_extraction, today=REFERENCE_TODAY)
        self.assertEqual(future_result.status, "NEEDS_REVIEW")
        self.assertTrue(any("future" in err.lower() for err in future_result.errors))

    def test_invalid_tax_ids_fail(self) -> None:
        invalid_ids = (
            "29ABCDE1234F1X5",  # Missing 'Z' at position 14
            "29ABCDE1234F0Z5",  # Invalid entity char '0' at position 13
            "29ABCDE1234F1Z",   # Truncated 14-char GSTIN
            "INVALID",          # No digits
            "123",              # Too short
            "TAX@12345",        # Invalid symbol
        )
        for bad_tax_id in invalid_ids:
            with self.subTest(bad_tax_id=bad_tax_id):
                extraction = _make_valid_extraction(
                    tax_id=ExtractedField[str](value=bad_tax_id, confidence=0.95)
                )
                result = validate_invoice(extraction, today=REFERENCE_TODAY)
                self.assertEqual(result.status, "NEEDS_REVIEW")
                self.assertTrue(any("tax_id" in err for err in result.errors))

    def test_missing_required_fields_fail_while_zero_total_is_allowed(self) -> None:
        missing_vendor = _make_valid_extraction(
            vendor_name=ExtractedField[str](value="   ", confidence=0.0)
        )
        res_vendor = validate_invoice(missing_vendor, today=REFERENCE_TODAY)
        self.assertEqual(res_vendor.status, "NEEDS_REVIEW")
        self.assertIn("Missing required field: vendor_name.", res_vendor.errors)

        missing_date = _make_valid_extraction(
            invoice_date=ExtractedField[str](value=None, confidence=0.0)
        )
        res_date = validate_invoice(missing_date, today=REFERENCE_TODAY)
        self.assertEqual(res_date.status, "NEEDS_REVIEW")
        self.assertIn("Missing required field: invoice_date.", res_date.errors)

        missing_total = _make_valid_extraction(
            total_amount=ExtractedField[float](value=None, confidence=0.0)
        )
        res_total = validate_invoice(missing_total, today=REFERENCE_TODAY)
        self.assertEqual(res_total.status, "NEEDS_REVIEW")
        self.assertIn("Missing required field: total_amount.", res_total.errors)

        # 0.0 is a valid numeric total, not a missing value
        zero_total = _make_valid_extraction(
            line_items=ExtractedField[list[LineItem]](
                value=[LineItem(description="Free credit", total=0.0, confidence=0.95)],
                confidence=0.95,
            ),
            subtotal=ExtractedField[float](value=0.0, confidence=0.95),
            tax_amount=ExtractedField[float](value=0.0, confidence=0.95),
            total_amount=ExtractedField[float](value=0.0, confidence=0.95),
        )
        res_zero = validate_invoice(zero_total, today=REFERENCE_TODAY)
        self.assertEqual(res_zero.status, "APPROVED", msg=res_zero.errors)

    def test_confidence_threshold_check(self) -> None:
        # Exactly 0.85 should pass
        boundary = _make_valid_extraction(
            vendor_name=ExtractedField[str](value="Acme Supplies", confidence=0.85)
        )
        self.assertEqual(validate_invoice(boundary, today=REFERENCE_TODAY).status, "APPROVED")

        # Below 0.85 on scalar field, outer line_items, and individual line item should trigger NEEDS_REVIEW
        low_conf = _make_valid_extraction(
            vendor_name=ExtractedField[str](value="Acme Supplies", confidence=0.84),
            tax_id=ExtractedField[str](value="29ABCDE1234F1Z5", confidence=0.60),
            line_items=ExtractedField[list[LineItem]](
                value=[
                    LineItem(description="Widget A", total=100.0, confidence=0.70),
                    LineItem(description="Service B", total=50.0, confidence=0.95),
                ],
                confidence=0.80,
            ),
        )
        result = validate_invoice(low_conf, today=REFERENCE_TODAY)
        self.assertEqual(result.status, "NEEDS_REVIEW")
        self.assertEqual(result.errors, [])
        self.assertEqual(
            result.low_confidence_fields,
            ["vendor_name", "tax_id", "line_items", "line_items[0]"],
        )

    def test_math_non_finite_value_fails(self) -> None:
        extraction = _make_valid_extraction(
            subtotal=ExtractedField[float](value=float("nan"), confidence=0.95),
        )
        result = validate_invoice(extraction, today=REFERENCE_TODAY)
        self.assertEqual(result.status, "NEEDS_REVIEW")
        self.assertTrue(any("finite number" in err for err in result.errors))

    def test_math_omitted_subtotal_checks_line_items_against_total(self) -> None:
        valid_no_subtotal = _make_valid_extraction(
            subtotal=ExtractedField[float](value=None, confidence=0.0),
            tax_amount=ExtractedField[float](value=None, confidence=0.0),
            total_amount=ExtractedField[float](value=150.0, confidence=0.95),
        )
        self.assertEqual(
            validate_invoice(valid_no_subtotal, today=REFERENCE_TODAY).status,
            "APPROVED",
        )

        mismatch_no_subtotal = _make_valid_extraction(
            subtotal=ExtractedField[float](value=None, confidence=0.0),
            tax_amount=ExtractedField[float](value=None, confidence=0.0),
            total_amount=ExtractedField[float](value=160.0, confidence=0.95),
        )
        mismatch_res = validate_invoice(mismatch_no_subtotal, today=REFERENCE_TODAY)
        self.assertEqual(mismatch_res.status, "NEEDS_REVIEW")
        self.assertTrue(any("total_amount" in err for err in mismatch_res.errors))

    def test_cli_main_runs_extraction_and_validation(self) -> None:
        extraction = _make_valid_extraction()
        stdout_buf = io.StringIO()
        with (
            patch("app.validator.extract_invoice", return_value=extraction) as mock_extract,
            patch("app.validator.validate_invoice", wraps=validate_invoice),
            contextlib.redirect_stdout(stdout_buf),
        ):
            exit_code = main(["data/sample_bills/sample_bill.pdf"])

        self.assertEqual(exit_code, 0)
        mock_extract.assert_called_once_with("data/sample_bills/sample_bill.pdf", model="gemini-3.5-flash-lite")
        payload = json.loads(stdout_buf.getvalue())
        self.assertIn("validation", payload)
        self.assertIn("extraction", payload)
        self.assertIn(payload["validation"]["status"], ("APPROVED", "NEEDS_REVIEW"))

    def test_cli_main_returns_nonzero_on_extraction_error(self) -> None:
        stderr_buf = io.StringIO()
        with (
            patch("app.validator.extract_invoice", side_effect=FileNotFoundError("not found")),
            contextlib.redirect_stderr(stderr_buf),
        ):
            exit_code = main(["missing.pdf"])

        self.assertEqual(exit_code, 1)
        self.assertIn("Error: not found", stderr_buf.getvalue())

    def test_cli_script_direct_invocation_help(self) -> None:
        proc = subprocess.run(
            [sys.executable, str(PROJECT_ROOT / "app" / "validator.py"), "--help"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        self.assertIn("file_path", proc.stdout)


if __name__ == "__main__":
    unittest.main()
