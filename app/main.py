"""FastAPI backend wiring invoice extraction, validation, and SQLite review workflow."""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Any, Literal, Optional, Union
import uuid

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import Response
from pydantic import BaseModel, Field, ValidationError

if __package__ in (None, ""):
    _project_root = str(Path(__file__).resolve().parent.parent)
    if _project_root not in sys.path:
        sys.path.insert(0, _project_root)

from app.database import (  # noqa: E402
    DEFAULT_DB_PATH,
    create_invoice_record,
    get_invoice,
    init_db,
    list_approved_invoices,
    list_review_invoices,
    review_invoice_record,
)
from app.extractor import (  # noqa: E402
    ExtractedField,
    InvoiceExtraction,
    LineItem,
    extract_invoice,
    render_invoice_as_png,
)
from app.validator import validate_invoice  # noqa: E402

DEFAULT_UPLOADS_DIR = Path(__file__).resolve().parent.parent / "data" / "uploads"
ALLOWED_EXTENSIONS = {".pdf", ".jpg", ".jpeg", ".png", ".webp", ".gif", ".bmp"}

_SCALAR_FIELD_TYPES: dict[str, Any] = {
    "vendor_name": str,
    "invoice_date": str,
    "invoice_number": str,
    "tax_id": str,
    "subtotal": float,
    "tax_amount": float,
    "total_amount": float,
}
_EDITABLE_FIELDS = set(_SCALAR_FIELD_TYPES) | {"line_items"}


class InvoiceRecordResponse(BaseModel):
    """API representation of an invoice record."""

    id: int
    filename: str
    file_path: str
    status: Literal["NEEDS_REVIEW", "APPROVED"]
    extraction: InvoiceExtraction
    validation_errors: list[str]
    low_confidence_fields: list[str]
    created_at: str
    reviewed_at: Optional[str] = None
    review_note: Optional[str] = None
    force_approved: bool = False
    approved_at: Optional[str] = None


class ReviewUpdateRequest(BaseModel):
    """Human review update payload supporting full, nested, or flat field edits."""

    extraction: Optional[InvoiceExtraction] = None
    edited_fields: Optional[dict[str, Any]] = None
    vendor_name: Optional[Union[ExtractedField[str], str]] = None
    invoice_date: Optional[Union[ExtractedField[str], str]] = None
    invoice_number: Optional[Union[ExtractedField[str], str]] = None
    tax_id: Optional[Union[ExtractedField[str], str]] = None
    line_items: Optional[Union[ExtractedField[list[LineItem]], list[dict[str, Any]]]] = None
    subtotal: Optional[Union[ExtractedField[float], float]] = None
    tax_amount: Optional[Union[ExtractedField[float], float]] = None
    total_amount: Optional[Union[ExtractedField[float], float]] = None
    force_approve: bool = Field(default=False)
    review_note: Optional[str] = None


def _coerce_scalar_field(
    field_name: str,
    raw_value: Any,
    existing_field: ExtractedField[Any],
) -> ExtractedField[Any]:
    """Normalize a reviewer-edited scalar field into an ExtractedField."""
    value_type = _SCALAR_FIELD_TYPES[field_name]
    field_model = ExtractedField[value_type]  # type: ignore[valid-type]

    if isinstance(raw_value, ExtractedField):
        return field_model.model_validate(raw_value.model_dump())

    if isinstance(raw_value, dict):
        payload = dict(raw_value)
        if "confidence" not in payload:
            payload["confidence"] = 1.0 if payload.get("value") is not None else 0.0
        if "bounding_box" not in payload:
            payload["bounding_box"] = existing_field.bounding_box
        return field_model.model_validate(payload)

    is_present = raw_value is not None and (
        not isinstance(raw_value, str) or bool(raw_value.strip())
    )
    return field_model.model_validate(
        {
            "value": raw_value,
            "confidence": 1.0 if is_present else 0.0,
            "bounding_box": existing_field.bounding_box,
        }
    )


def _coerce_line_items_field(
    raw_value: Any,
    existing_field: ExtractedField[list[LineItem]],
) -> ExtractedField[list[LineItem]]:
    """Normalize reviewer-edited line_items into an ExtractedField[list[LineItem]]."""
    field_model = ExtractedField[list[LineItem]]

    if isinstance(raw_value, ExtractedField):
        return field_model.model_validate(raw_value.model_dump())

    if isinstance(raw_value, dict):
        payload = dict(raw_value)
        items = payload.get("value") or []
        if "confidence" not in payload:
            payload["confidence"] = 1.0 if items else 0.0
        if "bounding_box" not in payload:
            payload["bounding_box"] = existing_field.bounding_box
        return field_model.model_validate(payload)

    if isinstance(raw_value, list):
        normalized_items: list[Any] = []
        for item in raw_value:
            if isinstance(item, dict):
                item_copy = dict(item)
                item_copy.setdefault("confidence", 1.0)
                normalized_items.append(item_copy)
            else:
                normalized_items.append(item)
        return field_model.model_validate(
            {
                "value": normalized_items,
                "confidence": 1.0 if normalized_items else 0.0,
                "bounding_box": existing_field.bounding_box,
            }
        )

    raise HTTPException(
        status_code=422,
        detail="Invalid format for 'line_items'; expected list or ExtractedField object.",
    )


def _merge_review_edits(
    base_extraction: InvoiceExtraction,
    payload: ReviewUpdateRequest,
) -> InvoiceExtraction:
    """Apply full or partial review edits onto an existing InvoiceExtraction."""
    updated = payload.extraction if payload.extraction is not None else base_extraction
    edits: dict[str, Any] = {}

    if payload.edited_fields:
        unknown = sorted(set(payload.edited_fields) - _EDITABLE_FIELDS)
        if unknown:
            raise HTTPException(
                status_code=400,
                detail=f"Unknown editable field(s): {', '.join(unknown)}.",
            )
        edits.update(payload.edited_fields)

    for field_name in _EDITABLE_FIELDS:
        if field_name in payload.model_fields_set:
            edits[field_name] = getattr(payload, field_name)

    if not edits:
        return updated

    update_kwargs: dict[str, Any] = {}
    try:
        for field_name, raw_value in edits.items():
            if field_name == "line_items":
                update_kwargs["line_items"] = _coerce_line_items_field(
                    raw_value, updated.line_items
                )
            else:
                update_kwargs[field_name] = _coerce_scalar_field(
                    field_name, raw_value, getattr(updated, field_name)
                )
    except ValidationError as exc:
        raise HTTPException(status_code=422, detail=exc.errors()) from exc

    return updated.model_copy(update=update_kwargs)


def create_app(
    db_path: str | Path = DEFAULT_DB_PATH,
    uploads_dir: str | Path = DEFAULT_UPLOADS_DIR,
) -> FastAPI:
    """Build and configure the FastAPI application."""
    application = FastAPI(title="Invoice Extractor & Review API")
    resolved_db = Path(db_path)
    resolved_uploads = Path(uploads_dir)
    resolved_uploads.mkdir(parents=True, exist_ok=True)
    init_db(resolved_db)

    application.state.db_path = resolved_db
    application.state.uploads_dir = resolved_uploads

    @application.post("/invoices/upload", response_model=InvoiceRecordResponse)
    async def upload_invoice(request: Request, file: UploadFile = File(...)) -> dict[str, Any]:
        """Accept a PDF or image upload, extract and validate it, and persist the result."""
        safe_name = Path(file.filename or "").name
        suffix = Path(safe_name).suffix.lower()
        if not safe_name or suffix not in ALLOWED_EXTENSIONS:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Unsupported file type '{suffix or 'unknown'}'. "
                    f"Allowed extensions: {', '.join(sorted(ALLOWED_EXTENSIONS))}."
                ),
            )

        content = await file.read()
        if not content:
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")

        target_uploads = Path(request.app.state.uploads_dir)
        target_uploads.mkdir(parents=True, exist_ok=True)
        saved_path = target_uploads / f"{uuid.uuid4().hex}_{safe_name}"
        saved_path.write_bytes(content)

        try:
            extraction = extract_invoice(saved_path)
        except (FileNotFoundError, ValueError) as exc:
            saved_path.unlink(missing_ok=True)
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            saved_path.unlink(missing_ok=True)
            raise HTTPException(status_code=502, detail=f"Extraction failed: {exc}") from exc

        validation = validate_invoice(extraction)
        target_db = Path(request.app.state.db_path)
        return create_invoice_record(
            filename=safe_name,
            file_path=saved_path,
            extraction=extraction,
            validation=validation,
            db_path=target_db,
        )

    @application.get("/invoices/review", response_model=list[InvoiceRecordResponse])
    def get_review_queue(request: Request) -> list[dict[str, Any]]:
        """Return all invoices currently waiting with status == 'NEEDS_REVIEW'."""
        return list_review_invoices(db_path=Path(request.app.state.db_path))

    @application.get("/invoices/approved", response_model=list[InvoiceRecordResponse])
    def get_approved_invoices(request: Request) -> list[dict[str, Any]]:
        """Return all finalized records from approved_invoices."""
        return list_approved_invoices(db_path=Path(request.app.state.db_path))

    @application.get("/invoices/{invoice_id}/image")
    def get_invoice_image(invoice_id: int, request: Request) -> Response:
        """Render and return the invoice page as a PNG image."""
        record = get_invoice(invoice_id, db_path=Path(request.app.state.db_path))
        if record is None:
            raise HTTPException(status_code=404, detail=f"Invoice {invoice_id} not found.")

        try:
            png_bytes = render_invoice_as_png(Path(record["file_path"]))
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        return Response(content=png_bytes, media_type="image/png")

    @application.put("/invoices/{invoice_id}/review", response_model=InvoiceRecordResponse)
    def review_invoice(
        invoice_id: int,
        payload: ReviewUpdateRequest,
        request: Request,
    ) -> dict[str, Any]:
        """Apply reviewer edits, re-validate, and approve when valid or overridden."""
        target_db = Path(request.app.state.db_path)
        existing = get_invoice(invoice_id, db_path=target_db)
        if existing is None:
            raise HTTPException(status_code=404, detail=f"Invoice {invoice_id} not found.")

        base_extraction = InvoiceExtraction.model_validate(existing["extraction"])
        updated_extraction = _merge_review_edits(base_extraction, payload)

        try:
            updated = review_invoice_record(
                invoice_id,
                updated_extraction,
                force_approve=payload.force_approve,
                review_note=payload.review_note,
                db_path=target_db,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        assert updated is not None
        return updated

    return application


app = create_app()
