"""Invoice and bill structured data extractor using Google Gemini and Pydantic."""

from __future__ import annotations

import argparse
import io
import logging
import os
from pathlib import Path
import re
import sys
import time
from typing import Annotated, Generic, Optional, TypeVar

from dotenv import load_dotenv
from google import genai
from google.genai import errors, types
from PIL import Image, ImageOps, UnidentifiedImageError
from pydantic import BaseModel, Field
import pymupdf

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "gemini-3.5-flash-lite"
FALLBACK_MODEL = "gemini-3.5-flash"
RETRY_BACKOFF_SECONDS = (2, 4)
TRANSIENT_STATUS_CODES = {429, 503}
TRANSIENT_STATUS_NAMES = {"RESOURCE_EXHAUSTED", "UNAVAILABLE"}
_TRANSIENT_MSG_RE = re.compile(r"\b(503|429|UNAVAILABLE|RESOURCE_EXHAUSTED)\b", re.IGNORECASE)
MAX_INLINE_BYTES = 18 * 1024 * 1024
PDF_DPI = 200
MIME_TYPES = {
    "JPEG": "image/jpeg",
    "PNG": "image/png",
    "WEBP": "image/webp",
    "GIF": "image/gif",
    "BMP": "image/bmp",
}

T = TypeVar("T")
Coord = Annotated[int, Field(ge=0, le=1000)]


class ExtractedField(BaseModel, Generic[T]):
    """A single extracted field with confidence and normalized bounding box."""

    value: Optional[T] = Field(
        default=None,
        description="Extracted value for this field, or null if not present on the document.",
    )
    confidence: float = Field(
        ge=0.0,
        le=1.0,
        description="Confidence score between 0.0 (not found/uncertain) and 1.0 (certain).",
    )
    bounding_box: Optional[list[Coord]] = Field(
        default=None,
        min_length=4,
        max_length=4,
        description="Normalized bounding box [ymin, xmin, ymax, xmax] scaled 0 to 1000, or null if not found.",
    )


class LineItem(BaseModel):
    """A single line item extracted from an invoice or bill."""

    description: str = Field(description="Item or service description.")
    quantity: Optional[float] = Field(default=None, description="Item quantity, if present.")
    unit_price: Optional[float] = Field(default=None, description="Unit price as a number, if present.")
    total: Optional[float] = Field(default=None, description="Line total amount as a number, if present.")
    confidence: float = Field(ge=0.0, le=1.0, description="Confidence score between 0.0 and 1.0.")
    bounding_box: Optional[list[Coord]] = Field(
        default=None,
        min_length=4,
        max_length=4,
        description="Normalized bounding box [ymin, xmin, ymax, xmax] scaled 0 to 1000.",
    )


class InvoiceExtraction(BaseModel):
    """Structured extraction output for a bill or invoice image."""

    vendor_name: ExtractedField[str] = Field(description="Name of the vendor or merchant.")
    invoice_date: ExtractedField[str] = Field(
        description="Invoice or bill date (ISO YYYY-MM-DD when unambiguous, otherwise as printed)."
    )
    invoice_number: ExtractedField[str] = Field(description="Invoice, receipt, or bill number/ID.")
    tax_id: ExtractedField[str] = Field(
        description="Vendor tax ID, VAT, GST, TIN, or ABN number if present."
    )
    line_items: ExtractedField[list[LineItem]] = Field(
        description="List of line items with bounding_box covering the line-items section."
    )
    subtotal: ExtractedField[float] = Field(description="Subtotal amount before tax, as a numeric value.")
    tax_amount: ExtractedField[float] = Field(description="Total tax amount, as a numeric value.")
    total_amount: ExtractedField[float] = Field(description="Final total amount due/paid, as a numeric value.")


EXTRACTION_PROMPT = """\
Analyze the provided invoice or bill image and extract the following fields:
- vendor_name: The business/vendor name issuing the bill or invoice.
- invoice_date: The invoice/bill date (prefer YYYY-MM-DD format if unambiguous).
- invoice_number: The invoice, bill, or receipt identifier.
- tax_id: The vendor's tax identification number (e.g., Tax ID, VAT, GST, EIN, ABN).
- line_items: All itemized products/services with description, quantity, unit_price, total, confidence, and row bounding_box. The outer line_items bounding_box should enclose the entire line-items table/region.
- subtotal: Pre-tax subtotal as a plain number (no currency symbols).
- tax_amount: Total tax charged as a plain number (no currency symbols).
- total_amount: Final total amount as a plain number (no currency symbols).

Rules:
1. For every field, return `value`, `confidence` (float in [0.0, 1.0]), and `bounding_box` as [ymin, xmin, ymax, xmax] normalized to integers in [0, 1000] relative to the image dimensions.
2. If a scalar field is absent or unreadable, set `value` to null, `confidence` to 0.0, and `bounding_box` to null. Do not invent values.
3. If no line items are present, set `line_items.value` to [], `confidence` to 0.0, and `bounding_box` to null.
4. Ensure bounding boxes tightly enclose the corresponding text or region in the image.
"""


def _load_api_key() -> str:
    """Load GEMINI_API_KEY from environment or .env file."""
    load_dotenv()
    if not os.getenv("GEMINI_API_KEY"):
        project_env = Path(__file__).resolve().parent.parent / ".env"
        if project_env.is_file():
            load_dotenv(dotenv_path=project_env)

    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError(
            "GEMINI_API_KEY is not set. Add it to your .env file or environment."
        )
    return api_key


def render_pdf_first_page_png(pdf_path: Path, dpi: int = PDF_DPI) -> bytes:
    """Render the first page of a PDF at the requested DPI into PNG bytes."""
    try:
        with pymupdf.open(pdf_path) as doc:
            if not doc.is_pdf:
                raise ValueError(f"Unsupported or invalid PDF file: {pdf_path}")
            if doc.needs_pass:
                raise ValueError(f"Encrypted PDF files are not supported: {pdf_path}")
            if doc.page_count < 1:
                raise ValueError(f"PDF file contains no pages: {pdf_path}")
            pixmap = doc[0].get_pixmap(dpi=dpi)
            return pixmap.tobytes("png")
    except (pymupdf.FileDataError, RuntimeError) as exc:
        raise ValueError(f"Unsupported or invalid PDF file: {pdf_path}") from exc


def render_invoice_as_png(file_path: Path) -> bytes:
    """Render an invoice PDF or image (EXIF-normalized) into PNG bytes."""
    if not file_path.exists():
        raise FileNotFoundError(f"Invoice file not found: {file_path}")
    if not file_path.is_file():
        raise ValueError(f"Path is not a file: {file_path}")

    if file_path.suffix.lower() == ".pdf":
        return render_pdf_first_page_png(file_path)

    try:
        with Image.open(file_path) as img:
            transposed = ImageOps.exif_transpose(img)
            if transposed.mode not in ("RGB", "RGBA", "L"):
                transposed = transposed.convert("RGB")
            buffer = io.BytesIO()
            transposed.save(buffer, format="PNG")
            return buffer.getvalue()
    except UnidentifiedImageError as exc:
        raise ValueError(f"Unsupported or invalid image file: {file_path}") from exc


def _prepare_pdf_part(pdf_path: Path) -> types.Part:
    """Render the first page of a PDF at 200 DPI into an in-memory PNG Part."""
    return types.Part.from_bytes(
        data=render_pdf_first_page_png(pdf_path),
        mime_type="image/png",
    )


def _prepare_image_part(image_path: Path) -> types.Part:
    """Validate an image or PDF file and build a Gemini inline-data Part."""
    if not image_path.exists():
        raise FileNotFoundError(f"Image file not found: {image_path}")
    if not image_path.is_file():
        raise ValueError(f"Path is not a file: {image_path}")

    if image_path.suffix.lower() == ".pdf":
        return _prepare_pdf_part(image_path)

    try:
        with Image.open(image_path) as img:
            img_format = img.format
            orientation = img.getexif().get(274, 1)
            raw_size = image_path.stat().st_size

            # Pass original bytes directly when upright, standard MIME type, and within size limits.
            if orientation == 1 and img_format in MIME_TYPES and raw_size <= MAX_INLINE_BYTES:
                return types.Part.from_bytes(
                    data=image_path.read_bytes(),
                    mime_type=MIME_TYPES[img_format],
                )

            transposed = ImageOps.exif_transpose(img)
            if transposed.mode not in ("RGB", "L"):
                transposed = transposed.convert("RGB")

            buffer = io.BytesIO()
            transposed.save(buffer, format="JPEG", quality=92)
            return types.Part.from_bytes(data=buffer.getvalue(), mime_type="image/jpeg")
    except UnidentifiedImageError as exc:
        raise ValueError(f"Unsupported or invalid image file: {image_path}") from exc


def _is_transient_api_error(exc: Exception) -> bool:
    """Return True for transient 503 UNAVAILABLE or 429 RESOURCE_EXHAUSTED Gemini errors."""
    if isinstance(exc, errors.APIError):
        if exc.code in TRANSIENT_STATUS_CODES:
            return True
        if (exc.status or "").upper() in TRANSIENT_STATUS_NAMES:
            return True
        if exc.code:
            return False
    return bool(_TRANSIENT_MSG_RE.search(str(exc)))


def _generate_with_retries(
    client: genai.Client,
    image_part: types.Part,
    model: str,
) -> InvoiceExtraction:
    """Call Gemini generate_content with exponential backoff retries on 503/429 errors."""
    config = types.GenerateContentConfig(
        temperature=0.0,
        response_mime_type="application/json",
        response_schema=InvoiceExtraction,
    )
    max_attempts = len(RETRY_BACKOFF_SECONDS) + 1
    for attempt in range(max_attempts):
        try:
            response = client.models.generate_content(
                model=model,
                contents=[image_part, EXTRACTION_PROMPT],
                config=config,
            )
            if isinstance(response.parsed, InvoiceExtraction):
                return response.parsed
            if response.text:
                return InvoiceExtraction.model_validate_json(response.text)
            raise RuntimeError("Gemini API returned an empty response.")
        except Exception as exc:
            if not _is_transient_api_error(exc) or attempt >= len(RETRY_BACKOFF_SECONDS):
                raise
            delay = RETRY_BACKOFF_SECONDS[attempt]
            logger.warning(
                "Transient Gemini error on %s (%s); retrying in %ss (attempt %d/%d).",
                model,
                exc,
                delay,
                attempt + 1,
                max_attempts,
            )
            time.sleep(delay)

    raise RuntimeError(f"Exhausted retries for model {model}.")  # pragma: no cover


def extract_invoice(image_path: str | Path, model: str = DEFAULT_MODEL) -> InvoiceExtraction:
    """Extract structured invoice fields, confidences, and bounding boxes from an image."""
    api_key = _load_api_key()
    image_part = _prepare_image_part(Path(image_path))
    client = genai.Client(api_key=api_key)

    try:
        return _generate_with_retries(client, image_part, model)
    except Exception as exc:
        if model == DEFAULT_MODEL and _is_transient_api_error(exc):
            logger.warning(
                "Model %s remained unavailable after retries (%s); falling back to %s.",
                model,
                exc,
                FALLBACK_MODEL,
            )
            return _generate_with_retries(client, image_part, FALLBACK_MODEL)
        raise


def main(argv: Optional[list[str]] = None) -> int:
    """CLI entry point for invoice extraction."""
    parser = argparse.ArgumentParser(
        description="Extract structured invoice fields with confidence and bounding boxes."
    )
    parser.add_argument("image_path", help="Path to the invoice or bill image.")
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help=f"Gemini model ID to use (default: {DEFAULT_MODEL}).",
    )
    args = parser.parse_args(argv)

    try:
        extraction = extract_invoice(args.image_path, model=args.model)
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(extraction.model_dump_json(indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
