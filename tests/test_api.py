"""Integration tests for FastAPI endpoints and SQLite approval guards."""

from __future__ import annotations

from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
from PIL import Image
import pymupdf

from app.database import create_invoice_record, save_approved_invoice
from app.extractor import ExtractedField, InvoiceExtraction, LineItem
from app.main import create_app
from app.validator import ValidationResult


def _valid_extraction() -> InvoiceExtraction:
    """Create a valid InvoiceExtraction that passes all validator checks."""
    return InvoiceExtraction(
        vendor_name=ExtractedField[str](value="Acme Supplies Pvt Ltd", confidence=0.96),
        invoice_date=ExtractedField[str](value="2026-12-01", confidence=0.95),
        invoice_number=ExtractedField[str](value="INV-1001", confidence=0.94),
        tax_id=ExtractedField[str](value="29ABCDE1234F1Z5", confidence=0.93),
        line_items=ExtractedField[list[LineItem]](
            value=[
                LineItem(
                    description="Consulting Services",
                    quantity=1.0,
                    unit_price=100.0,
                    total=100.0,
                    confidence=0.95,
                )
            ],
            confidence=0.95,
        ),
        subtotal=ExtractedField[float](value=100.0, confidence=0.96),
        tax_amount=ExtractedField[float](value=18.0, confidence=0.95),
        total_amount=ExtractedField[float](value=118.0, confidence=0.97),
    )


def _invalid_extraction() -> InvoiceExtraction:
    """Create an InvoiceExtraction that fails math and confidence validation."""
    return InvoiceExtraction(
        vendor_name=ExtractedField[str](value="Acme Supplies Pvt Ltd", confidence=0.72),
        invoice_date=ExtractedField[str](value="2026-12-01", confidence=0.95),
        invoice_number=ExtractedField[str](value="INV-1002", confidence=0.94),
        tax_id=ExtractedField[str](value="29ABCDE1234F1Z5", confidence=0.93),
        line_items=ExtractedField[list[LineItem]](
            value=[
                LineItem(
                    description="Consulting Services",
                    quantity=1.0,
                    unit_price=100.0,
                    total=100.0,
                    confidence=0.95,
                )
            ],
            confidence=0.95,
        ),
        subtotal=ExtractedField[float](value=100.0, confidence=0.96),
        tax_amount=ExtractedField[float](value=18.0, confidence=0.95),
        total_amount=ExtractedField[float](value=130.0, confidence=0.97),
    )


def _make_sample_pdf_bytes() -> bytes:
    """Create a minimal single-page PDF in memory."""
    doc = pymupdf.open()
    page = doc.new_page(width=200, height=200)
    page.insert_text((20, 40), "Sample Invoice")
    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


class InvoiceAPITests(unittest.TestCase):
    """End-to-end API and SQLite invariant tests."""

    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self._tmpdir.name)
        self.db_path = self.tmp_path / "test_invoices.db"
        self.uploads_dir = self.tmp_path / "uploads"
        self.app = create_app(db_path=self.db_path, uploads_dir=self.uploads_dir)
        self.client = TestClient(self.app)

    def tearDown(self) -> None:
        self.client.close()
        self._tmpdir.cleanup()

    def _query_db(self, sql: str, params: tuple[object, ...] = ()) -> list[sqlite3.Row]:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        try:
            return conn.execute(sql, params).fetchall()
        finally:
            conn.close()

    def test_invalid_invoice_goes_to_review_queue_and_is_blocked_from_approved_table(
        self,
    ) -> None:
        pdf_bytes = _make_sample_pdf_bytes()
        with patch("app.main.extract_invoice", return_value=_invalid_extraction()):
            response = self.client.post(
                "/invoices/upload",
                files={"file": ("bad_bill.pdf", pdf_bytes, "application/pdf")},
            )

        self.assertEqual(response.status_code, 200, msg=response.text)
        body = response.json()
        self.assertEqual(body["status"], "NEEDS_REVIEW")
        self.assertEqual(body["filename"], "bad_bill.pdf")
        self.assertTrue(Path(body["file_path"]).is_file())
        self.assertEqual(Path(body["file_path"]).parent, self.uploads_dir)
        self.assertIn("vendor_name", body["low_confidence_fields"])
        self.assertTrue(any("total_amount" in err for err in body["validation_errors"]))

        # Review queue contains it; approved list does not
        review_resp = self.client.get("/invoices/review")
        self.assertEqual(review_resp.status_code, 200)
        self.assertEqual(len(review_resp.json()), 1)
        self.assertEqual(review_resp.json()[0]["id"], body["id"])

        approved_resp = self.client.get("/invoices/approved")
        self.assertEqual(approved_resp.status_code, 200)
        self.assertEqual(approved_resp.json(), [])

        # Verify SQLite state directly
        invoice_rows = self._query_db("SELECT * FROM invoices")
        self.assertEqual(len(invoice_rows), 1)
        self.assertEqual(invoice_rows[0]["status"], "NEEDS_REVIEW")
        self.assertIsNone(invoice_rows[0]["reviewed_at"])

        approved_rows = self._query_db("SELECT * FROM approved_invoices")
        self.assertEqual(approved_rows, [])

    def test_database_guards_block_unvalidated_insert_into_approved_invoices(self) -> None:
        # 1. Forged ValidationResult(status='APPROVED') on invalid extraction still goes to NEEDS_REVIEW
        record = create_invoice_record(
            filename="forged.pdf",
            file_path=self.uploads_dir / "forged.pdf",
            extraction=_invalid_extraction(),
            validation=ValidationResult(status="APPROVED", errors=[], low_confidence_fields=[]),
            db_path=self.db_path,
        )
        self.assertEqual(record["status"], "NEEDS_REVIEW")
        self.assertEqual(self._query_db("SELECT * FROM approved_invoices"), [])

        # 2. Direct Python save_approved_invoice without passing validation or note fails
        with self.assertRaises(ValueError):
            save_approved_invoice(
                record["id"],
                _invalid_extraction(),
                force_approve=False,
                db_path=self.db_path,
            )

        with self.assertRaises(ValueError):
            save_approved_invoice(
                record["id"],
                _invalid_extraction(),
                force_approve=True,
                review_note="   ",
                db_path=self.db_path,
            )

        # 3. Raw SQL insert into approved_invoices for NEEDS_REVIEW invoice is aborted by SQLite trigger
        conn = sqlite3.connect(self.db_path)
        try:
            with self.assertRaises(sqlite3.IntegrityError):
                conn.execute(
                    """
                    INSERT INTO approved_invoices (
                        invoice_id, filename, file_path, extraction_json,
                        validation_errors_json, low_confidence_json,
                        force_approved, review_note, created_at, reviewed_at, approved_at
                    )
                    VALUES (?, 'forged.pdf', '/tmp/forged.pdf', '{}', '[]', '[]', 0, NULL, '2026-12-07', NULL, '2026-12-07')
                    """,
                    (record["id"],),
                )
        finally:
            conn.close()

    def test_valid_invoice_upload_is_approved_and_image_endpoint_returns_png(self) -> None:
        pdf_bytes = _make_sample_pdf_bytes()
        with patch("app.main.extract_invoice", return_value=_valid_extraction()):
            upload_resp = self.client.post(
                "/invoices/upload",
                files={"file": ("good_bill.pdf", pdf_bytes, "application/pdf")},
            )

        self.assertEqual(upload_resp.status_code, 200, msg=upload_resp.text)
        body = upload_resp.json()
        self.assertEqual(body["status"], "APPROVED")

        self.assertEqual(self.client.get("/invoices/review").json(), [])
        approved_list = self.client.get("/invoices/approved").json()
        self.assertEqual(len(approved_list), 1)
        self.assertEqual(approved_list[0]["id"], body["id"])

        img_resp = self.client.get(f"/invoices/{body['id']}/image")
        self.assertEqual(img_resp.status_code, 200)
        self.assertEqual(img_resp.headers["content-type"], "image/png")
        self.assertEqual(img_resp.content[:8], b"\x89PNG\r\n\x1a\n")

        # Also test JPEG upload renders as PNG on /image
        jpg_path = self.tmp_path / "sample.jpg"
        Image.new("RGB", (60, 40), color="white").save(jpg_path, format="JPEG")
        with patch("app.main.extract_invoice", return_value=_valid_extraction()):
            jpg_upload = self.client.post(
                "/invoices/upload",
                files={"file": ("sample.jpg", jpg_path.read_bytes(), "image/jpeg")},
            )
        self.assertEqual(jpg_upload.status_code, 200)
        jpg_id = jpg_upload.json()["id"]
        jpg_img_resp = self.client.get(f"/invoices/{jpg_id}/image")
        self.assertEqual(jpg_img_resp.status_code, 200)
        self.assertEqual(jpg_img_resp.headers["content-type"], "image/png")
        self.assertEqual(jpg_img_resp.content[:8], b"\x89PNG\r\n\x1a\n")

        self.assertEqual(self.client.get("/invoices/99999/image").status_code, 404)

    def test_human_review_fixes_and_force_approve_override(self) -> None:
        pdf_bytes = _make_sample_pdf_bytes()
        with patch("app.main.extract_invoice", return_value=_invalid_extraction()):
            resp_a = self.client.post(
                "/invoices/upload",
                files={"file": ("review_fix.pdf", pdf_bytes, "application/pdf")},
            )
            resp_b = self.client.post(
                "/invoices/upload",
                files={"file": ("review_override.pdf", pdf_bytes, "application/pdf")},
            )

        id_a = resp_a.json()["id"]
        id_b = resp_b.json()["id"]

        # Partial fix (only total_amount fixed, vendor_name still low confidence) stays NEEDS_REVIEW
        partial = self.client.put(
            f"/invoices/{id_a}/review",
            json={"total_amount": 118.0},
        )
        self.assertEqual(partial.status_code, 200, msg=partial.text)
        self.assertEqual(partial.json()["status"], "NEEDS_REVIEW")
        self.assertEqual(self._query_db("SELECT * FROM approved_invoices"), [])

        # Complete fix moves invoice A to APPROVED and into approved_invoices
        fixed = self.client.put(
            f"/invoices/{id_a}/review",
            json={"vendor_name": "Acme Supplies Pvt Ltd"},
        )
        self.assertEqual(fixed.status_code, 200, msg=fixed.text)
        self.assertEqual(fixed.json()["status"], "APPROVED")
        self.assertIsNotNone(fixed.json()["reviewed_at"])
        self.assertEqual(len(self._query_db("SELECT * FROM approved_invoices")), 1)

        # force_approve=true WITHOUT review_note is rejected and stays NEEDS_REVIEW
        bad_override = self.client.put(
            f"/invoices/{id_b}/review",
            json={"force_approve": True, "review_note": "   "},
        )
        self.assertEqual(bad_override.status_code, 400)
        self.assertEqual(len(self.client.get("/invoices/review").json()), 1)
        self.assertEqual(len(self._query_db("SELECT * FROM approved_invoices")), 1)

        # force_approve=true WITH review_note approves and records override in approved_invoices
        override_ok = self.client.put(
            f"/invoices/{id_b}/review",
            json={
                "force_approve": True,
                "review_note": "Verified surcharge discrepancy with vendor.",
            },
        )
        self.assertEqual(override_ok.status_code, 200, msg=override_ok.text)
        self.assertEqual(override_ok.json()["status"], "APPROVED")
        self.assertTrue(override_ok.json()["force_approved"])
        self.assertEqual(
            override_ok.json()["review_note"],
            "Verified surcharge discrepancy with vendor.",
        )
        self.assertEqual(self.client.get("/invoices/review").json(), [])
        self.assertEqual(len(self.client.get("/invoices/approved").json()), 2)

    def test_upload_rejects_unsupported_extension_and_empty_file(self) -> None:
        bad_ext = self.client.post(
            "/invoices/upload",
            files={"file": ("notes.txt", b"hello", "text/plain")},
        )
        self.assertEqual(bad_ext.status_code, 400)

        empty_pdf = self.client.post(
            "/invoices/upload",
            files={"file": ("empty.pdf", b"", "application/pdf")},
        )
        self.assertEqual(empty_pdf.status_code, 400)


if __name__ == "__main__":
    unittest.main()
