"""SQLite persistence layer for invoice review queue and approved records."""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
import sys
from typing import Any, Iterator, Literal, Optional

if __package__ in (None, ""):
    _project_root = str(Path(__file__).resolve().parent.parent)
    if _project_root not in sys.path:
        sys.path.insert(0, _project_root)

from app.extractor import InvoiceExtraction  # noqa: E402
from app.validator import ValidationResult, validate_invoice  # noqa: E402

DEFAULT_DB_PATH = Path(__file__).resolve().parent.parent / "invoices.db"
InvoiceStatus = Literal["NEEDS_REVIEW", "APPROVED"]

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS invoices (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    filename TEXT NOT NULL,
    file_path TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('NEEDS_REVIEW', 'APPROVED')),
    extraction_json TEXT NOT NULL,
    validation_errors_json TEXT NOT NULL,
    low_confidence_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    reviewed_at TEXT,
    review_note TEXT,
    force_approved INTEGER NOT NULL DEFAULT 0 CHECK (force_approved IN (0, 1))
);

CREATE TABLE IF NOT EXISTS approved_invoices (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    invoice_id INTEGER NOT NULL UNIQUE REFERENCES invoices(id) ON DELETE CASCADE,
    filename TEXT NOT NULL,
    file_path TEXT NOT NULL,
    extraction_json TEXT NOT NULL,
    validation_errors_json TEXT NOT NULL,
    low_confidence_json TEXT NOT NULL,
    force_approved INTEGER NOT NULL DEFAULT 0 CHECK (force_approved IN (0, 1)),
    review_note TEXT,
    created_at TEXT NOT NULL,
    reviewed_at TEXT,
    approved_at TEXT NOT NULL,
    CHECK (
        (validation_errors_json = '[]' AND low_confidence_json = '[]')
        OR (
            force_approved = 1
            AND review_note IS NOT NULL
            AND length(trim(review_note)) > 0
        )
    )
);

CREATE TRIGGER IF NOT EXISTS enforce_approved_invoices_insert
BEFORE INSERT ON approved_invoices
FOR EACH ROW
BEGIN
    SELECT RAISE(ABORT, 'Cannot insert unapproved invoice into approved_invoices')
    WHERE NOT EXISTS (
        SELECT 1 FROM invoices
        WHERE id = NEW.invoice_id AND status = 'APPROVED'
    );
END;

CREATE TRIGGER IF NOT EXISTS enforce_approved_invoices_update
BEFORE UPDATE ON approved_invoices
FOR EACH ROW
BEGIN
    SELECT RAISE(ABORT, 'Cannot keep unapproved invoice in approved_invoices')
    WHERE NOT EXISTS (
        SELECT 1 FROM invoices
        WHERE id = NEW.invoice_id AND status = 'APPROVED'
    );
END;
"""


def _utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat()


@contextmanager
def get_connection(db_path: str | Path = DEFAULT_DB_PATH) -> Iterator[sqlite3.Connection]:
    """Open a SQLite connection with foreign keys enabled and row factory set."""
    resolved = Path(db_path)
    resolved.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(resolved)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(db_path: str | Path = DEFAULT_DB_PATH) -> None:
    """Create database tables and validation-guard triggers if they do not exist."""
    with get_connection(db_path) as conn:
        conn.executescript(_SCHEMA_SQL)


def _deserialize_invoice_row(row: sqlite3.Row, *, id_key: str = "id") -> dict[str, Any]:
    """Convert a SQLite invoice or approved_invoices row into an API-ready dictionary."""
    data = dict(row)
    invoice_id = data[id_key]
    return {
        "id": invoice_id,
        "filename": data["filename"],
        "file_path": data["file_path"],
        "status": data.get("status", "APPROVED"),
        "extraction": json.loads(data["extraction_json"]),
        "validation_errors": json.loads(data["validation_errors_json"]),
        "low_confidence_fields": json.loads(data["low_confidence_json"]),
        "created_at": data["created_at"],
        "reviewed_at": data["reviewed_at"],
        "review_note": data.get("review_note"),
        "force_approved": bool(data.get("force_approved", 0)),
        **({"approved_at": data["approved_at"]} if "approved_at" in data else {}),
    }


def _assert_can_approve(
    validation: ValidationResult,
    *,
    force_approve: bool = False,
    review_note: Optional[str] = None,
) -> bool:
    """Validate approval eligibility; return True if approved via override."""
    if validation.status == "APPROVED" and not validation.errors and not validation.low_confidence_fields:
        return False

    if force_approve:
        if review_note and review_note.strip():
            return True
        raise ValueError("A non-empty review_note is required when force_approve=True.")

    raise ValueError(
        "Cannot insert record with failed validation into approved_invoices "
        "without passing validation or an explicit human review override."
    )


def _upsert_approved_invoice(
    conn: sqlite3.Connection,
    *,
    invoice_id: int,
    filename: str,
    file_path: str,
    extraction_json: str,
    validation: ValidationResult,
    force_approve: bool,
    review_note: Optional[str],
    created_at: str,
    reviewed_at: Optional[str],
) -> None:
    """Persist an approved invoice record after enforcing approval invariants."""
    is_override = _assert_can_approve(
        validation,
        force_approve=force_approve,
        review_note=review_note,
    )
    cleaned_note = review_note.strip() if review_note and review_note.strip() else None
    errors_json = json.dumps(validation.errors)
    low_conf_json = json.dumps(validation.low_confidence_fields)
    approved_at = _utc_now_iso()

    conn.execute(
        """
        INSERT INTO approved_invoices (
            invoice_id,
            filename,
            file_path,
            extraction_json,
            validation_errors_json,
            low_confidence_json,
            force_approved,
            review_note,
            created_at,
            reviewed_at,
            approved_at
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(invoice_id) DO UPDATE SET
            filename = excluded.filename,
            file_path = excluded.file_path,
            extraction_json = excluded.extraction_json,
            validation_errors_json = excluded.validation_errors_json,
            low_confidence_json = excluded.low_confidence_json,
            force_approved = excluded.force_approved,
            review_note = excluded.review_note,
            reviewed_at = excluded.reviewed_at,
            approved_at = excluded.approved_at
        """,
        (
            invoice_id,
            filename,
            file_path,
            extraction_json,
            errors_json,
            low_conf_json,
            1 if is_override else 0,
            cleaned_note,
            created_at,
            reviewed_at,
            approved_at,
        ),
    )


def create_invoice_record(
    filename: str,
    file_path: str | Path,
    extraction: InvoiceExtraction,
    validation: Optional[ValidationResult] = None,
    *,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> dict[str, Any]:
    """Insert an extracted invoice into `invoices`, and into `approved_invoices` if APPROVED."""
    # Re-run validate_invoice so forged APPROVED results cannot bypass validation.
    verified = validate_invoice(extraction)
    if validation is None:
        effective_validation = verified
    elif validation.status == "APPROVED" and verified.status != "APPROVED":
        effective_validation = verified
    else:
        effective_validation = validation

    extraction_json = extraction.model_dump_json()
    errors_json = json.dumps(effective_validation.errors)
    low_conf_json = json.dumps(effective_validation.low_confidence_fields)
    created_at = _utc_now_iso()
    status: InvoiceStatus = effective_validation.status
    file_path_str = str(file_path)

    with get_connection(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO invoices (
                filename,
                file_path,
                status,
                extraction_json,
                validation_errors_json,
                low_confidence_json,
                created_at,
                reviewed_at,
                review_note,
                force_approved
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, NULL, NULL, 0)
            """,
            (
                filename,
                file_path_str,
                status,
                extraction_json,
                errors_json,
                low_conf_json,
                created_at,
            ),
        )
        invoice_id = int(cursor.lastrowid)

        if status == "APPROVED":
            _upsert_approved_invoice(
                conn,
                invoice_id=invoice_id,
                filename=filename,
                file_path=file_path_str,
                extraction_json=extraction_json,
                validation=effective_validation,
                force_approve=False,
                review_note=None,
                created_at=created_at,
                reviewed_at=None,
            )

        row = conn.execute("SELECT * FROM invoices WHERE id = ?", (invoice_id,)).fetchone()
        assert row is not None
        return _deserialize_invoice_row(row)


def save_approved_invoice(
    invoice_id: int,
    extraction: InvoiceExtraction,
    *,
    force_approve: bool = False,
    review_note: Optional[str] = None,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> dict[str, Any]:
    """Insert an existing invoice into `approved_invoices` only when valid or overridden."""
    verified = validate_invoice(extraction)
    is_override = _assert_can_approve(
        verified,
        force_approve=force_approve,
        review_note=review_note,
    )
    cleaned_note = review_note.strip() if review_note and review_note.strip() else None
    extraction_json = extraction.model_dump_json()
    errors_json = json.dumps(verified.errors)
    low_conf_json = json.dumps(verified.low_confidence_fields)
    reviewed_at = _utc_now_iso()

    with get_connection(db_path) as conn:
        existing = conn.execute("SELECT * FROM invoices WHERE id = ?", (invoice_id,)).fetchone()
        if existing is None:
            raise LookupError(f"Invoice {invoice_id} not found.")

        conn.execute(
            """
            UPDATE invoices
            SET status = 'APPROVED',
                extraction_json = ?,
                validation_errors_json = ?,
                low_confidence_json = ?,
                reviewed_at = ?,
                review_note = ?,
                force_approved = ?
            WHERE id = ?
            """,
            (
                extraction_json,
                errors_json,
                low_conf_json,
                reviewed_at,
                cleaned_note,
                1 if is_override else 0,
                invoice_id,
            ),
        )

        _upsert_approved_invoice(
            conn,
            invoice_id=invoice_id,
            filename=existing["filename"],
            file_path=existing["file_path"],
            extraction_json=extraction_json,
            validation=verified,
            force_approve=force_approve,
            review_note=cleaned_note,
            created_at=existing["created_at"],
            reviewed_at=reviewed_at,
        )

        row = conn.execute("SELECT * FROM invoices WHERE id = ?", (invoice_id,)).fetchone()
        assert row is not None
        return _deserialize_invoice_row(row)


def review_invoice_record(
    invoice_id: int,
    extraction: InvoiceExtraction,
    *,
    force_approve: bool = False,
    review_note: Optional[str] = None,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> Optional[dict[str, Any]]:
    """Apply reviewer edits, re-validate, and approve when valid or explicitly overridden."""
    verified = validate_invoice(extraction)
    extraction_json = extraction.model_dump_json()
    errors_json = json.dumps(verified.errors)
    low_conf_json = json.dumps(verified.low_confidence_fields)
    reviewed_at = _utc_now_iso()
    cleaned_note = review_note.strip() if review_note and review_note.strip() else None

    if verified.status == "APPROVED":
        new_status: InvoiceStatus = "APPROVED"
        is_override = False
    elif force_approve:
        _assert_can_approve(verified, force_approve=True, review_note=cleaned_note)
        new_status = "APPROVED"
        is_override = True
    else:
        new_status = "NEEDS_REVIEW"
        is_override = False

    with get_connection(db_path) as conn:
        existing = conn.execute("SELECT * FROM invoices WHERE id = ?", (invoice_id,)).fetchone()
        if existing is None:
            return None

        conn.execute(
            """
            UPDATE invoices
            SET status = ?,
                extraction_json = ?,
                validation_errors_json = ?,
                low_confidence_json = ?,
                reviewed_at = ?,
                review_note = ?,
                force_approved = ?
            WHERE id = ?
            """,
            (
                new_status,
                extraction_json,
                errors_json,
                low_conf_json,
                reviewed_at,
                cleaned_note,
                1 if is_override else 0,
                invoice_id,
            ),
        )

        if new_status == "APPROVED":
            _upsert_approved_invoice(
                conn,
                invoice_id=invoice_id,
                filename=existing["filename"],
                file_path=existing["file_path"],
                extraction_json=extraction_json,
                validation=verified,
                force_approve=is_override,
                review_note=cleaned_note,
                created_at=existing["created_at"],
                reviewed_at=reviewed_at,
            )
        else:
            conn.execute("DELETE FROM approved_invoices WHERE invoice_id = ?", (invoice_id,))

        row = conn.execute("SELECT * FROM invoices WHERE id = ?", (invoice_id,)).fetchone()
        assert row is not None
        return _deserialize_invoice_row(row)


def get_invoice(
    invoice_id: int,
    *,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> Optional[dict[str, Any]]:
    """Fetch a single invoice record by ID."""
    with get_connection(db_path) as conn:
        row = conn.execute("SELECT * FROM invoices WHERE id = ?", (invoice_id,)).fetchone()
        if row is None:
            return None
        return _deserialize_invoice_row(row)


def list_review_invoices(*, db_path: str | Path = DEFAULT_DB_PATH) -> list[dict[str, Any]]:
    """Return all invoices currently awaiting review (`status = 'NEEDS_REVIEW'`)."""
    with get_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT * FROM invoices
            WHERE status = 'NEEDS_REVIEW'
            ORDER BY id ASC
            """
        ).fetchall()
        return [_deserialize_invoice_row(row) for row in rows]


def list_approved_invoices(*, db_path: str | Path = DEFAULT_DB_PATH) -> list[dict[str, Any]]:
    """Return all finalized records from `approved_invoices`."""
    with get_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT * FROM approved_invoices
            ORDER BY id ASC
            """
        ).fetchall()
        return [_deserialize_invoice_row(row, id_key="invoice_id") for row in rows]
