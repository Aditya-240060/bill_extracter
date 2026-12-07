"""Unit tests for app.extractor retry and model fallback logic."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, call, patch

from google.genai import errors
from PIL import Image

from app.extractor import (
    DEFAULT_MODEL,
    FALLBACK_MODEL,
    ExtractedField,
    InvoiceExtraction,
    _is_transient_api_error,
    extract_invoice,
)


def _sample_extraction() -> InvoiceExtraction:
    """Create a minimal valid InvoiceExtraction result for mocked Gemini responses."""
    return InvoiceExtraction(
        vendor_name=ExtractedField[str](value="Acme Corp", confidence=0.95),
        invoice_date=ExtractedField[str](value="2026-12-01", confidence=0.95),
        invoice_number=ExtractedField[str](value="INV-1", confidence=0.95),
        tax_id=ExtractedField[str](value="29ABCDE1234F1Z5", confidence=0.95),
        line_items=ExtractedField(value=[], confidence=0.0),
        subtotal=ExtractedField[float](value=100.0, confidence=0.95),
        tax_amount=ExtractedField[float](value=18.0, confidence=0.95),
        total_amount=ExtractedField[float](value=118.0, confidence=0.95),
    )


def _make_503_error() -> errors.ServerError:
    return errors.ServerError(
        503,
        {"error": {"code": 503, "status": "UNAVAILABLE", "message": "Model overloaded"}},
    )


def _make_429_error() -> errors.ClientError:
    return errors.ClientError(
        429,
        {"error": {"code": 429, "status": "RESOURCE_EXHAUSTED", "message": "Rate limit"}},
    )


def _make_400_error() -> errors.ClientError:
    return errors.ClientError(
        400,
        {"error": {"code": 400, "status": "INVALID_ARGUMENT", "message": "503px bad image"}},
    )


class ExtractorRetryAndFallbackTests(unittest.TestCase):
    """Tests for 503/429 retries with backoff and fallback to gemini-3.5-flash."""

    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.img_path = Path(self._tmpdir.name) / "bill.png"
        Image.new("RGB", (60, 40), color="white").save(self.img_path, format="PNG")

    def tearDown(self) -> None:
        self._tmpdir.cleanup()

    def test_is_transient_api_error_classification(self) -> None:
        self.assertTrue(_is_transient_api_error(_make_503_error()))
        self.assertTrue(_is_transient_api_error(_make_429_error()))
        self.assertFalse(_is_transient_api_error(_make_400_error()))
        self.assertTrue(_is_transient_api_error(RuntimeError("503 UNAVAILABLE")))
        self.assertFalse(_is_transient_api_error(RuntimeError("Empty response")))

    def test_retries_with_exponential_backoff_and_recovers_on_primary_model(self) -> None:
        expected = _sample_extraction()
        ok_response = MagicMock(parsed=expected, text=None)
        mock_client = MagicMock()
        mock_client.models.generate_content.side_effect = [
            _make_503_error(),
            _make_429_error(),
            ok_response,
        ]

        with (
            patch("app.extractor._load_api_key", return_value="test-key"),
            patch("app.extractor.genai.Client", return_value=mock_client),
            patch("app.extractor.time.sleep") as mock_sleep,
        ):
            result = extract_invoice(self.img_path)

        self.assertEqual(result, expected)
        self.assertEqual(mock_sleep.call_args_list, [call(2), call(4)])
        models_called = [
            kw.kwargs["model"] for kw in mock_client.models.generate_content.call_args_list
        ]
        self.assertEqual(models_called, [DEFAULT_MODEL, DEFAULT_MODEL, DEFAULT_MODEL])

    def test_falls_back_to_flash_when_flash_lite_stays_unavailable(self) -> None:
        expected = _sample_extraction()
        ok_response = MagicMock(parsed=expected, text=None)
        mock_client = MagicMock()
        mock_client.models.generate_content.side_effect = [
            _make_503_error(),
            _make_429_error(),
            _make_503_error(),
            ok_response,
        ]

        with (
            patch("app.extractor._load_api_key", return_value="test-key"),
            patch("app.extractor.genai.Client", return_value=mock_client),
            patch("app.extractor.time.sleep") as mock_sleep,
        ):
            result = extract_invoice(self.img_path)

        self.assertEqual(result, expected)
        self.assertEqual(mock_sleep.call_args_list, [call(2), call(4)])
        models_called = [
            kw.kwargs["model"] for kw in mock_client.models.generate_content.call_args_list
        ]
        self.assertEqual(
            models_called,
            [DEFAULT_MODEL, DEFAULT_MODEL, DEFAULT_MODEL, FALLBACK_MODEL],
        )

    def test_non_transient_error_fails_immediately_without_retries_or_fallback(self) -> None:
        mock_client = MagicMock()
        mock_client.models.generate_content.side_effect = _make_400_error()

        with (
            patch("app.extractor._load_api_key", return_value="test-key"),
            patch("app.extractor.genai.Client", return_value=mock_client),
            patch("app.extractor.time.sleep") as mock_sleep,
        ):
            with self.assertRaises(errors.ClientError):
                extract_invoice(self.img_path)

        mock_sleep.assert_not_called()
        self.assertEqual(mock_client.models.generate_content.call_count, 1)

    def test_explicit_non_lite_model_does_not_fallback_when_exhausted(self) -> None:
        mock_client = MagicMock()
        mock_client.models.generate_content.side_effect = [
            _make_503_error(),
            _make_503_error(),
            _make_503_error(),
        ]

        with (
            patch("app.extractor._load_api_key", return_value="test-key"),
            patch("app.extractor.genai.Client", return_value=mock_client),
            patch("app.extractor.time.sleep") as mock_sleep,
        ):
            with self.assertRaises(errors.ServerError):
                extract_invoice(self.img_path, model=FALLBACK_MODEL)

        self.assertEqual(mock_sleep.call_args_list, [call(2), call(4)])
        self.assertEqual(mock_client.models.generate_content.call_count, 3)


if __name__ == "__main__":
    unittest.main()
