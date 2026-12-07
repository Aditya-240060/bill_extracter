"""Validation checks and CLI runner for extracted invoice data."""

from __future__ import annotations

import argparse
from datetime import date, datetime
from decimal import Decimal, InvalidOperation
import json
import math
from pathlib import Path
import re
import sys
from typing import Literal, Optional

from pydantic import BaseModel, Field

if __package__ in (None, ""):
    _project_root = str(Path(__file__).resolve().parent.parent)
    if _project_root not in sys.path:
        sys.path.insert(0, _project_root)

from app.extractor import (  # noqa: E402
    DEFAULT_MODEL,
    ExtractedField,
    InvoiceExtraction,
    extract_invoice,
)

MATH_TOLERANCE = Decimal("0.02")
CONFIDENCE_THRESHOLD = 0.85

GSTIN_PATTERN = re.compile(r"^[0-9]{2}[A-Z]{5}[0-9]{4}[A-Z][1-9A-Z]Z[0-9A-Z]$")
_ATTEMPTED_GSTIN_PATTERN = re.compile(r"^\d{2}[A-Za-z]{5}\d{4}")
STANDARD_TAX_ID_PATTERN = re.compile(
    r"^(?=.*\d)(?!.*--)[A-Za-z0-9](?:[A-Za-z0-9-]{4,18}[A-Za-z0-9])$"
)

_ORDINAL_SUFFIX_RE = re.compile(r"(?<=\d)(st|nd|rd|th)\b", re.IGNORECASE)
_DATE_FORMATS = (
    "%Y-%m-%d",
    "%Y/%m/%d",
    "%Y.%m.%d",
    "%d-%m-%Y",
    "%d/%m/%Y",
    "%d.%m.%Y",
    "%m/%d/%Y",
    "%m-%d-%Y",
    "%b %d, %Y",
    "%B %d, %Y",
    "%b %d %Y",
    "%B %d %Y",
    "%d %b %Y",
    "%d %B %Y",
    "%d-%b-%Y",
    "%d-%B-%Y",
    "%d/%b/%Y",
    "%d/%B/%Y",
)

_SCALAR_FIELDS = (
    "vendor_name",
    "invoice_date",
    "invoice_number",
    "tax_id",
    "subtotal",
    "tax_amount",
    "total_amount",
)
_REQUIRED_FIELDS = ("vendor_name", "invoice_date", "total_amount")


class ValidationResult(BaseModel):
    """Result of validating an InvoiceExtraction."""

    status: Literal["APPROVED", "NEEDS_REVIEW"]
    errors: list[str] = Field(default_factory=list)
    low_confidence_fields: list[str] = Field(default_factory=list)


def _has_value(field: ExtractedField[object]) -> bool:
    """Return True if an extracted field holds a non-empty value."""
    if field.value is None:
        return False
    if isinstance(field.value, str):
        return bool(field.value.strip())
    return True


def _to_decimal(value: float, field_name: str, errors: list[str]) -> Optional[Decimal]:
    """Convert a finite float to Decimal, recording an error otherwise."""
    if not math.isfinite(value):
        errors.append(f"Field '{field_name}' must be a finite number, got {value}.")
        return None
    try:
        return Decimal(str(value))
    except InvalidOperation:
        errors.append(f"Field '{field_name}' has invalid numeric value: {value}.")
        return None


def _parse_invoice_date(raw_date: str) -> Optional[date]:
    """Parse common invoice date string formats into a calendar date."""
    cleaned = _ORDINAL_SUFFIX_RE.sub("", " ".join(raw_date.strip().split()))
    if not cleaned:
        return None

    # Handle ISO dates and ISO timestamps (e.g. 2026-12-07 or 2026-12-07T10:30:00Z).
    if re.match(r"^\d{4}-\d{2}-\d{2}(?:[T\s].*)?$", cleaned):
        try:
            return datetime.fromisoformat(cleaned).date()
        except ValueError:
            return None

    for fmt in _DATE_FORMATS:
        try:
            return datetime.strptime(cleaned, fmt).date()
        except ValueError:
            continue
    return None


def _check_math(extraction: InvoiceExtraction, errors: list[str]) -> None:
    """Verify line-item totals sum to subtotal and subtotal + tax equals total."""
    items = extraction.line_items.value or []
    subtotal_val = extraction.subtotal.value
    tax_val = extraction.tax_amount.value
    total_val = extraction.total_amount.value

    subtotal_dec = (
        _to_decimal(subtotal_val, "subtotal", errors) if subtotal_val is not None else None
    )
    tax_dec = _to_decimal(tax_val, "tax_amount", errors) if tax_val is not None else Decimal("0")
    total_dec = _to_decimal(total_val, "total_amount", errors) if total_val is not None else None

    if items:
        line_sum = Decimal("0")
        all_totals_present = True
        for idx, item in enumerate(items):
            if item.total is None:
                errors.append(f"Line item {idx} ({item.description}) is missing a total amount.")
                all_totals_present = False
                continue
            item_dec = _to_decimal(item.total, f"line_items[{idx}].total", errors)
            if item_dec is None:
                all_totals_present = False
                continue
            line_sum += item_dec

        if all_totals_present:
            if subtotal_dec is not None:
                if abs(line_sum - subtotal_dec) > MATH_TOLERANCE:
                    errors.append(
                        f"Sum of line items ({line_sum:.2f}) does not match subtotal "
                        f"({subtotal_dec:.2f}) within {MATH_TOLERANCE}."
                    )
            elif subtotal_val is None and total_dec is not None and tax_dec is not None:
                # When a receipt omits subtotal, verify line items + tax against total_amount.
                expected_from_lines = line_sum + tax_dec
                if abs(expected_from_lines - total_dec) > MATH_TOLERANCE:
                    errors.append(
                        f"Sum of line items ({line_sum:.2f}) + tax ({tax_dec:.2f}) = "
                        f"{expected_from_lines:.2f} does not match total_amount "
                        f"({total_dec:.2f}) within {MATH_TOLERANCE}."
                    )

    if subtotal_dec is not None and tax_dec is not None and total_dec is not None:
        expected_total = subtotal_dec + tax_dec
        if abs(expected_total - total_dec) > MATH_TOLERANCE:
            errors.append(
                f"Subtotal ({subtotal_dec:.2f}) + tax_amount ({tax_dec:.2f}) = "
                f"{expected_total:.2f} does not match total_amount ({total_dec:.2f}) "
                f"within {MATH_TOLERANCE}."
            )


def _check_date(
    extraction: InvoiceExtraction, reference_date: date, errors: list[str]
) -> None:
    """Validate invoice_date format and ensure it is not in the future."""
    if not _has_value(extraction.invoice_date):
        return

    raw_date = extraction.invoice_date.value
    assert raw_date is not None
    parsed = _parse_invoice_date(raw_date)
    if parsed is None:
        errors.append(f"Invalid invoice_date format: '{raw_date}'.")
        return

    if parsed > reference_date:
        errors.append(
            f"Invoice date {parsed.isoformat()} cannot be in the future "
            f"(today is {reference_date.isoformat()})."
        )


def _check_tax_id(extraction: InvoiceExtraction, errors: list[str]) -> None:
    """Validate tax_id against Indian GSTIN or standard alphanumeric tax ID patterns."""
    if not _has_value(extraction.tax_id):
        return

    assert extraction.tax_id.value is not None
    tax_id = extraction.tax_id.value.strip()

    if GSTIN_PATTERN.fullmatch(tax_id):
        return

    if _ATTEMPTED_GSTIN_PATTERN.match(tax_id):
        errors.append(f"Invalid Indian GSTIN tax_id format: '{tax_id}'.")
        return

    if STANDARD_TAX_ID_PATTERN.fullmatch(tax_id):
        return

    errors.append(f"Invalid tax_id format: '{tax_id}'.")


def _check_missing_and_confidence(
    extraction: InvoiceExtraction,
    confidence_threshold: float,
    errors: list[str],
    low_confidence_fields: list[str],
) -> None:
    """Flag missing required fields and any extracted fields below confidence threshold."""
    for field_name in _REQUIRED_FIELDS:
        field = getattr(extraction, field_name)
        if not _has_value(field):
            errors.append(f"Missing required field: {field_name}.")

    for field_name in _SCALAR_FIELDS:
        field = getattr(extraction, field_name)
        if _has_value(field):
            if field.confidence < confidence_threshold:
                low_confidence_fields.append(field_name)
        elif 0.0 < field.confidence < confidence_threshold:
            low_confidence_fields.append(field_name)

    items = extraction.line_items.value or []
    line_items_conf = extraction.line_items.confidence
    if items:
        if line_items_conf < confidence_threshold:
            low_confidence_fields.append("line_items")
        for idx, item in enumerate(items):
            if item.confidence < confidence_threshold:
                low_confidence_fields.append(f"line_items[{idx}]")
    elif 0.0 < line_items_conf < confidence_threshold:
        low_confidence_fields.append("line_items")


def validate_invoice(
    extraction: InvoiceExtraction,
    *,
    today: Optional[date] = None,
    confidence_threshold: float = CONFIDENCE_THRESHOLD,
) -> ValidationResult:
    """Run all validation checks on an InvoiceExtraction and return ValidationResult."""
    errors: list[str] = []
    low_confidence_fields: list[str] = []
    reference_date = today or date.today()

    _check_missing_and_confidence(
        extraction, confidence_threshold, errors, low_confidence_fields
    )
    _check_math(extraction, errors)
    _check_date(extraction, reference_date, errors)
    _check_tax_id(extraction, errors)

    status: Literal["APPROVED", "NEEDS_REVIEW"] = (
        "NEEDS_REVIEW" if (errors or low_confidence_fields) else "APPROVED"
    )
    return ValidationResult(
        status=status,
        errors=errors,
        low_confidence_fields=low_confidence_fields,
    )


def main(argv: Optional[list[str]] = None) -> int:
    """CLI entry point: extract invoice data from a PDF/image and validate it."""
    parser = argparse.ArgumentParser(
        description="Extract and validate structured invoice data from a PDF or image."
    )
    parser.add_argument("file_path", help="Path to the invoice or bill PDF/image.")
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help=f"Gemini model ID to use (default: {DEFAULT_MODEL}).",
    )
    args = parser.parse_args(argv)

    try:
        extraction = extract_invoice(args.file_path, model=args.model)
        validation = validate_invoice(extraction)
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    output = {
        "validation": validation.model_dump(),
        "extraction": extraction.model_dump(),
    }
    print(json.dumps(output, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
