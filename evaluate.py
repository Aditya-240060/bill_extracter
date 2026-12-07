"""Evaluation runner comparing invoice extraction and validation against ground_truth.json."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
import json
import math
from pathlib import Path
import time
from typing import Any, Optional

from app.extractor import DEFAULT_MODEL, InvoiceExtraction, extract_invoice
from app.validator import _parse_invoice_date, validate_invoice

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_EVAL_DIR = PROJECT_ROOT / "data" / "eval_bills"
DEFAULT_OUTPUT_PATH = PROJECT_ROOT / "eval_results.json"

EVALUATED_FIELDS = (
    "vendor_name",
    "invoice_date",
    "invoice_number",
    "tax_id",
    "subtotal",
    "tax_amount",
    "total_amount",
)
NUMERIC_FIELDS = {"subtotal", "tax_amount", "total_amount"}
NUMERIC_TOLERANCE = Decimal("0.02")


def _normalize_text(value: Optional[str]) -> Optional[str]:
    """Normalize optional strings by collapsing whitespace and lowercasing."""
    if value is None:
        return None
    cleaned = " ".join(value.strip().split())
    return cleaned.lower() if cleaned else None


def _compare_numeric(extracted: Any, expected: Any) -> bool:
    """Compare numeric invoice amounts within 0.02 tolerance."""
    if extracted is None and expected is None:
        return True
    if extracted is None or expected is None:
        return False
    try:
        ext_float = float(extracted)
        exp_float = float(expected)
    except (TypeError, ValueError):
        return False
    if not (math.isfinite(ext_float) and math.isfinite(exp_float)):
        return False
    try:
        return abs(Decimal(str(ext_float)) - Decimal(str(exp_float))) <= NUMERIC_TOLERANCE
    except InvalidOperation:
        return False


def compare_field(field_name: str, extracted: Any, expected: Any) -> bool:
    """Compare a single extracted field value against ground truth."""
    if field_name in NUMERIC_FIELDS:
        return _compare_numeric(extracted, expected)

    if field_name == "invoice_date":
        ext_norm = _normalize_text(extracted if isinstance(extracted, str) else None)
        exp_norm = _normalize_text(expected if isinstance(expected, str) else None)
        if ext_norm is None and exp_norm is None:
            return True
        if ext_norm is None or exp_norm is None:
            return False
        ext_date = _parse_invoice_date(ext_norm)
        exp_date = _parse_invoice_date(exp_norm)
        if ext_date is not None and exp_date is not None:
            return ext_date == exp_date
        return ext_norm == exp_norm

    return _normalize_text(extracted) == _normalize_text(expected)


def _extract_scalar_values(extraction: InvoiceExtraction) -> dict[str, Any]:
    """Pull evaluated scalar field values out of an InvoiceExtraction."""
    return {
        field_name: getattr(extraction, field_name).value
        for field_name in EVALUATED_FIELDS
    }


def format_markdown_summary(report: dict[str, Any]) -> str:
    """Render a clean Markdown summary table from an evaluation report."""
    summary = report["summary"]
    field_stats = summary["per_field_accuracy"]

    lines = [
        "## Invoice Extraction Evaluation Summary",
        "",
        "| Field | Correct | Total | Accuracy |",
        "| --- | ---: | ---: | ---: |",
    ]
    for field_name in EVALUATED_FIELDS:
        stat = field_stats[field_name]
        pct = f"{stat['accuracy'] * 100:.1f}%"
        lines.append(
            f"| `{field_name}` | {stat['correct']} | {stat['total']} | {pct} |"
        )

    auto_rate = f"{summary['auto_approval_rate'] * 100:.1f}%"
    catch_rate_val = summary["validation_catch_rate"]
    catch_rate_str = (
        f"{catch_rate_val * 100:.1f}% ({summary['caught_invalid_count']}/{summary['expected_invalid_count']})"
        if catch_rate_val is not None
        else "N/A (0 invalid bills)"
    )

    lines.extend(
        [
            "",
            "| Metric | Value |",
            "| --- | --- |",
            f"| Model | `{report['model']}` |",
            f"| Bills Evaluated | {summary['total_bills']} |",
            f"| Auto-Approval Rate | {auto_rate} ({summary['auto_approved_count']}/{summary['total_bills']}) |",
            f"| Validation Catch Rate | {catch_rate_str} |",
            f"| Average Latency / Bill | {summary['average_latency_seconds']:.3f}s |",
        ]
    )
    return "\n".join(lines)


def run_evaluation(
    eval_dir: Path = DEFAULT_EVAL_DIR,
    output_path: Optional[Path] = DEFAULT_OUTPUT_PATH,
    model: str = DEFAULT_MODEL,
    limit: Optional[int] = None,
) -> dict[str, Any]:
    """Run extraction + validation across data/eval_bills/ and compute metrics."""
    gt_path = eval_dir / "ground_truth.json"
    if not gt_path.is_file():
        raise FileNotFoundError(
            f"Ground truth manifest not found at {gt_path}. "
            "Run scripts/generate_eval_set.py first."
        )

    manifest = json.loads(gt_path.read_text(encoding="utf-8"))
    bills = manifest.get("bills", [])
    if limit is not None:
        bills = bills[:limit]
    if not bills:
        raise ValueError(f"No evaluation bills found in {gt_path}.")

    field_correct_counts = {field_name: 0 for field_name in EVALUATED_FIELDS}
    latencies: list[float] = []
    auto_approved_count = 0
    expected_invalid_count = 0
    caught_invalid_count = 0
    bill_results: list[dict[str, Any]] = []

    for entry in bills:
        filename = entry["filename"]
        bill_path = eval_dir / filename
        gt = entry["ground_truth"]
        expected_valid = bool(entry.get("expected_valid", True))
        if not expected_valid:
            expected_invalid_count += 1

        started = time.perf_counter()
        extraction_data: Optional[dict[str, Any]] = None
        validation_data: Optional[dict[str, Any]] = None
        extracted_scalars: dict[str, Any] = {field_name: None for field_name in EVALUATED_FIELDS}
        error_msg: Optional[str] = None
        validation_status = "ERROR"

        try:
            extraction = extract_invoice(bill_path, model=model)
            validation = validate_invoice(extraction)
            extraction_data = extraction.model_dump()
            validation_data = validation.model_dump()
            extracted_scalars = _extract_scalar_values(extraction)
            validation_status = validation.status
        except Exception as exc:
            error_msg = str(exc)

        latency = time.perf_counter() - started
        latencies.append(latency)

        field_matches: dict[str, bool] = {}
        for field_name in EVALUATED_FIELDS:
            matched = (
                False
                if error_msg is not None
                else compare_field(field_name, extracted_scalars[field_name], gt.get(field_name))
            )
            field_matches[field_name] = matched
            if matched:
                field_correct_counts[field_name] += 1

        if validation_status == "APPROVED":
            auto_approved_count += 1
        if not expected_valid and validation_status == "NEEDS_REVIEW":
            caught_invalid_count += 1

        bill_results.append(
            {
                "filename": filename,
                "layout": entry.get("layout"),
                "is_noisy": bool(entry.get("is_noisy", False)),
                "expected_valid": expected_valid,
                "expected_issues": entry.get("expected_issues", []),
                "latency_seconds": round(latency, 4),
                "validation_status": validation_status,
                "field_matches": field_matches,
                "extracted_values": extracted_scalars,
                "ground_truth_values": {k: gt.get(k) for k in EVALUATED_FIELDS},
                "validation": validation_data,
                "extraction": extraction_data,
                "error": error_msg,
            }
        )

    total_bills = len(bills)
    per_field_accuracy = {
        field_name: {
            "correct": field_correct_counts[field_name],
            "total": total_bills,
            "accuracy": round(field_correct_counts[field_name] / total_bills, 4),
        }
        for field_name in EVALUATED_FIELDS
    }
    auto_approval_rate = round(auto_approved_count / total_bills, 4)
    validation_catch_rate = (
        round(caught_invalid_count / expected_invalid_count, 4)
        if expected_invalid_count > 0
        else None
    )
    average_latency = round(sum(latencies) / total_bills, 4)

    report = {
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "model": model,
        "eval_dir": str(eval_dir),
        "summary": {
            "total_bills": total_bills,
            "per_field_accuracy": per_field_accuracy,
            "auto_approved_count": auto_approved_count,
            "auto_approval_rate": auto_approval_rate,
            "expected_invalid_count": expected_invalid_count,
            "caught_invalid_count": caught_invalid_count,
            "validation_catch_rate": validation_catch_rate,
            "average_latency_seconds": average_latency,
        },
        "results": bill_results,
    }

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    return report


def main(argv: Optional[list[str]] = None) -> int:
    """CLI entry point for invoice evaluation."""
    parser = argparse.ArgumentParser(
        description="Evaluate invoice extraction and validation against ground_truth.json."
    )
    parser.add_argument(
        "--eval-dir",
        type=Path,
        default=DEFAULT_EVAL_DIR,
        help=f"Directory containing eval images and ground_truth.json (default: {DEFAULT_EVAL_DIR}).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help=f"Path to save full JSON evaluation results (default: {DEFAULT_OUTPUT_PATH}).",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help=f"Gemini model ID to evaluate (default: {DEFAULT_MODEL}).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional limit on number of bills to evaluate.",
    )
    args = parser.parse_args(argv)

    report = run_evaluation(
        eval_dir=args.eval_dir,
        output_path=args.output,
        model=args.model,
        limit=args.limit,
    )
    print(format_markdown_summary(report))
    print(f"\nSaved full evaluation report to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
