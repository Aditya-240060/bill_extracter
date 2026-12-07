"""Streamlit review dashboard for uploading, inspecting, editing, and exporting invoices."""

from __future__ import annotations

import io
import os
import re
from typing import Any, Optional

import pandas as pd
from PIL import Image, ImageDraw, ImageFont
import requests
import streamlit as st

API_BASE_URL = os.getenv("INVOICE_API_URL", "http://127.0.0.1:8000").rstrip("/")
CONFIDENCE_THRESHOLD = 0.85

RED_COLOR = (220, 38, 38)
GREEN_COLOR = (22, 163, 74)
WHITE_COLOR = (255, 255, 255)

SCALAR_FIELD_ORDER = (
    "vendor_name",
    "invoice_date",
    "invoice_number",
    "tax_id",
    "subtotal",
    "tax_amount",
    "total_amount",
)
_LINE_ITEM_ERR_RE = re.compile(r"\bline item (\d+)\b", re.IGNORECASE)


def normalized_bbox_to_pixels(
    bbox: list[int] | tuple[int, int, int, int],
    width: int,
    height: int,
) -> Optional[tuple[int, int, int, int]]:
    """Convert normalized [ymin, xmin, ymax, xmax] (0-1000) into PIL (left, top, right, bottom)."""
    if len(bbox) != 4 or width <= 1 or height <= 1:
        return None
    ymin, xmin, ymax, xmax = bbox
    left = max(0, min(width - 2, int(round((xmin / 1000.0) * width))))
    top = max(0, min(height - 2, int(round((ymin / 1000.0) * height))))
    right = max(left + 1, min(width - 1, int(round((xmax / 1000.0) * width))))
    bottom = max(top + 1, min(height - 1, int(round((ymax / 1000.0) * height))))
    return (left, top, right, bottom)


def get_flagged_fields(record: dict[str, Any]) -> set[str]:
    """Collect field keys flagged for low confidence or validation errors."""
    flagged = set(record.get("low_confidence_fields") or [])
    extraction = record.get("extraction") or {}

    for field_name in SCALAR_FIELD_ORDER:
        field_data = extraction.get(field_name) or {}
        val = field_data.get("value")
        conf = field_data.get("confidence", 1.0)
        has_val = val is not None and (not isinstance(val, str) or bool(val.strip()))
        if has_val and conf < CONFIDENCE_THRESHOLD:
            flagged.add(field_name)

    line_items_field = extraction.get("line_items") or {}
    items = line_items_field.get("value") or []
    if items and line_items_field.get("confidence", 1.0) < CONFIDENCE_THRESHOLD:
        flagged.add("line_items")
    for idx, item in enumerate(items):
        if item.get("confidence", 1.0) < CONFIDENCE_THRESHOLD:
            flagged.add(f"line_items[{idx}]")

    for err in record.get("validation_errors") or []:
        lowered = err.lower()
        for field_name in SCALAR_FIELD_ORDER:
            if field_name in lowered or field_name.replace("_", " ") in lowered:
                flagged.add(field_name)
        if "+ tax (" in lowered:
            flagged.add("tax_amount")
        if "line items" in lowered or "line_items" in lowered:
            flagged.add("line_items")
        match = _LINE_ITEM_ERR_RE.search(err)
        if match:
            flagged.add(f"line_items[{match.group(1)}]")

    return flagged


def _draw_labeled_box(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    label: str,
    color: tuple[int, int, int],
    line_width: int,
    font: ImageFont.ImageFont | ImageFont.FreeTypeFont,
) -> None:
    """Draw a colored rectangle and compact readable label tag on an image."""
    left, top, right, bottom = box
    draw.rectangle((left, top, right, bottom), outline=color, width=line_width)

    text_bbox = draw.textbbox((0, 0), label, font=font)
    text_w = text_bbox[2] - text_bbox[0]
    text_h = text_bbox[3] - text_bbox[1]
    pad_x, pad_y = 4, 2

    label_top = top - text_h - (pad_y * 2) - 2
    if label_top < 0:
        label_top = top + 2
    label_left = left
    label_right = label_left + text_w + (pad_x * 2)
    label_bottom = label_top + text_h + (pad_y * 2)

    draw.rectangle((label_left, label_top, label_right, label_bottom), fill=color)
    draw.text((label_left + pad_x, label_top + pad_y), label, fill=WHITE_COLOR, font=font)


def draw_bounding_boxes(image: Image.Image, record: dict[str, Any]) -> Image.Image:
    """Draw red boxes for flagged/low-confidence fields and green boxes for high-confidence fields."""
    annotated = image.convert("RGB").copy()
    width, height = annotated.size
    draw = ImageDraw.Draw(annotated)

    line_width = max(2, min(width, height) // 350)
    font_size = max(12, min(20, width // 75))
    font = ImageFont.load_default(size=font_size)

    flagged = get_flagged_fields(record)
    extraction = record.get("extraction") or {}

    for field_name in SCALAR_FIELD_ORDER:
        field_data = extraction.get(field_name) or {}
        bbox = field_data.get("bounding_box")
        if not bbox:
            continue
        pixels = normalized_bbox_to_pixels(bbox, width, height)
        if pixels is None:
            continue
        is_flagged = field_name in flagged
        color = RED_COLOR if is_flagged else GREEN_COLOR
        conf = field_data.get("confidence", 0.0)
        _draw_labeled_box(draw, pixels, f"{field_name} ({conf:.2f})", color, line_width, font)

    line_items_field = extraction.get("line_items") or {}
    outer_bbox = line_items_field.get("bounding_box")
    if outer_bbox:
        pixels = normalized_bbox_to_pixels(outer_bbox, width, height)
        if pixels is not None:
            is_flagged = "line_items" in flagged
            color = RED_COLOR if is_flagged else GREEN_COLOR
            conf = line_items_field.get("confidence", 0.0)
            _draw_labeled_box(draw, pixels, f"line_items ({conf:.2f})", color, line_width, font)

    for idx, item in enumerate(line_items_field.get("value") or []):
        bbox = item.get("bounding_box")
        if not bbox:
            continue
        pixels = normalized_bbox_to_pixels(bbox, width, height)
        if pixels is None:
            continue
        item_key = f"line_items[{idx}]"
        is_flagged = item_key in flagged or "line_items" in flagged
        color = RED_COLOR if is_flagged else GREEN_COLOR
        conf = item.get("confidence", 0.0)
        _draw_labeled_box(draw, pixels, f"item_{idx + 1} ({conf:.2f})", color, line_width, font)

    return annotated


def _clean_optional_float(value: Any) -> Optional[float]:
    """Convert numeric cell values to float or None, avoiding NaN."""
    if value is None or pd.isna(value):
        return None
    return float(value)


def build_line_items_payload(
    edited_df: pd.DataFrame,
    original_items: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Convert edited DataFrame rows into LineItem dictionaries for PUT /review."""
    items_payload: list[dict[str, Any]] = []
    for idx, row in edited_df.reset_index(drop=True).iterrows():
        raw_desc = row.get("description")
        desc = "" if raw_desc is None or pd.isna(raw_desc) else str(raw_desc).strip()
        qty = _clean_optional_float(row.get("quantity"))
        unit_price = _clean_optional_float(row.get("unit_price"))
        total = _clean_optional_float(row.get("total"))

        if not desc and qty is None and unit_price is None and total is None:
            continue

        orig_bbox = (
            original_items[idx].get("bounding_box") if idx < len(original_items) else None
        )
        items_payload.append(
            {
                "description": desc,
                "quantity": qty,
                "unit_price": unit_price,
                "total": total,
                "confidence": 1.0,
                "bounding_box": orig_bbox,
            }
        )
    return items_payload


def build_approved_dataframe(records: list[dict[str, Any]]) -> pd.DataFrame:
    """Flatten approved invoice records into a clean tabular DataFrame."""
    rows: list[dict[str, Any]] = []
    for rec in records:
        ext = rec.get("extraction") or {}
        line_items = (ext.get("line_items") or {}).get("value") or []
        rows.append(
            {
                "id": rec.get("id"),
                "filename": rec.get("filename"),
                "vendor_name": (ext.get("vendor_name") or {}).get("value"),
                "invoice_date": (ext.get("invoice_date") or {}).get("value"),
                "invoice_number": (ext.get("invoice_number") or {}).get("value"),
                "tax_id": (ext.get("tax_id") or {}).get("value"),
                "subtotal": (ext.get("subtotal") or {}).get("value"),
                "tax_amount": (ext.get("tax_amount") or {}).get("value"),
                "total_amount": (ext.get("total_amount") or {}).get("value"),
                "line_items_count": len(line_items),
                "force_approved": bool(rec.get("force_approved", False)),
                "review_note": rec.get("review_note"),
                "approved_at": rec.get("approved_at") or rec.get("reviewed_at") or rec.get("created_at"),
            }
        )
    return pd.DataFrame(rows)


def _extract_error_detail(response: requests.Response) -> str:
    """Extract a readable error detail string from a failed HTTP response."""
    try:
        payload = response.json()
        if isinstance(payload, dict) and "detail" in payload:
            return str(payload["detail"])
    except ValueError:
        pass
    return response.text or f"HTTP {response.status_code}"


def _fetch_json(path: str) -> Any:
    """Perform a GET request to the FastAPI backend and return decoded JSON."""
    response = requests.get(f"{API_BASE_URL}{path}", timeout=30)
    if not response.ok:
        raise RuntimeError(_extract_error_detail(response))
    return response.json()


def _fetch_invoice_image(invoice_id: int) -> Image.Image:
    """Fetch rendered PNG bytes for an invoice from the backend."""
    response = requests.get(f"{API_BASE_URL}/invoices/{invoice_id}/image", timeout=30)
    if not response.ok:
        raise RuntimeError(_extract_error_detail(response))
    return Image.open(io.BytesIO(response.content))


def _render_upload_tab() -> None:
    """Render Tab 1: Upload Bill."""
    st.subheader("Upload Invoice or Bill")
    uploaded_file = st.file_uploader(
        "Choose a PDF, PNG, or JPG file",
        type=["pdf", "png", "jpg", "jpeg"],
    )

    if st.button("Upload & Process Bill", type="primary", disabled=uploaded_file is None):
        assert uploaded_file is not None
        mime_type = uploaded_file.type or "application/octet-stream"
        with st.spinner("Running Gemini extraction and validation checks..."):
            try:
                response = requests.post(
                    f"{API_BASE_URL}/invoices/upload",
                    files={"file": (uploaded_file.name, uploaded_file.getvalue(), mime_type)},
                    timeout=120,
                )
                if not response.ok:
                    st.error(f"Upload failed: {_extract_error_detail(response)}")
                else:
                    st.session_state["last_upload_result"] = response.json()
            except requests.RequestException as exc:
                st.error(
                    f"Could not connect to backend at {API_BASE_URL}. "
                    f"Ensure FastAPI is running. ({exc})"
                )

    result = st.session_state.get("last_upload_result")
    if result:
        status = result.get("status")
        invoice_id = result.get("id")
        if status == "APPROVED":
            st.success(
                f"Invoice #{invoice_id} ({result.get('filename')}) was **APPROVED** automatically "
                "and added to Approved Invoices."
            )
        else:
            st.warning(
                f"Invoice #{invoice_id} ({result.get('filename')}) was sent to **NEEDS_REVIEW**."
            )

        errors = result.get("validation_errors") or []
        low_conf = result.get("low_confidence_fields") or []
        if errors:
            st.markdown("**Validation Errors:**")
            for err in errors:
                st.error(err)
        if low_conf:
            st.markdown(f"**Low-Confidence Fields (< 0.85):** `{', '.join(low_conf)}`")

        ext = result.get("extraction") or {}
        st.markdown("**Extracted Summary:**")
        st.json(
            {
                "vendor_name": (ext.get("vendor_name") or {}).get("value"),
                "invoice_date": (ext.get("invoice_date") or {}).get("value"),
                "invoice_number": (ext.get("invoice_number") or {}).get("value"),
                "tax_id": (ext.get("tax_id") or {}).get("value"),
                "subtotal": (ext.get("subtotal") or {}).get("value"),
                "tax_amount": (ext.get("tax_amount") or {}).get("value"),
                "total_amount": (ext.get("total_amount") or {}).get("value"),
            }
        )


def _scalar_float_default(extraction: dict[str, Any], field_name: str) -> Optional[float]:
    """Return float value for a scalar numeric field, or None if missing."""
    val = (extraction.get(field_name) or {}).get("value")
    return float(val) if val is not None else None


def _scalar_str_default(extraction: dict[str, Any], field_name: str) -> str:
    """Return string value for a scalar text field, or empty string if missing."""
    val = (extraction.get(field_name) or {}).get("value")
    return "" if val is None else str(val)


def _render_review_tab() -> None:
    """Render Tab 2: Human Review Queue."""
    header_col, btn_col = st.columns([4, 1])
    with header_col:
        st.subheader("Pending Review Queue")
    with btn_col:
        if st.button("Refresh Queue"):
            st.rerun()

    feedback = st.session_state.pop("review_feedback", None)
    if feedback:
        st.success(feedback)

    try:
        pending_invoices: list[dict[str, Any]] = _fetch_json("/invoices/review")
    except (requests.RequestException, RuntimeError) as exc:
        st.error(f"Failed to load review queue from {API_BASE_URL}: {exc}")
        return

    if not pending_invoices:
        st.info("No invoices currently awaiting review (`NEEDS_REVIEW`).")
        return

    options = {
        inv["id"]: (
            f"#{inv['id']} — {inv['filename']} "
            f"({((inv.get('extraction') or {}).get('vendor_name') or {}).get('value') or 'Unknown Vendor'})"
        )
        for inv in pending_invoices
    }
    selected_id = st.selectbox(
        "Select an invoice to review",
        options=list(options.keys()),
        format_func=lambda inv_id: options[inv_id],
    )
    record = next(inv for inv in pending_invoices if inv["id"] == selected_id)
    extraction = record.get("extraction") or {}

    left_col, right_col = st.columns([1.1, 1.0], gap="large")

    with left_col:
        st.markdown("**Invoice Preview & Bounding Boxes**")
        st.caption("Red = low confidence (< 0.85) or validation error | Green = high confidence")
        try:
            raw_image = _fetch_invoice_image(selected_id)
            annotated = draw_bounding_boxes(raw_image, record)
            st.image(annotated, caption=record.get("filename"), width="stretch")
        except (requests.RequestException, RuntimeError) as exc:
            st.error(f"Could not load invoice image: {exc}")

    with right_col:
        st.markdown("**Validation Issues**")
        errors = record.get("validation_errors") or []
        low_conf = record.get("low_confidence_fields") or []
        if errors:
            for err in errors:
                st.error(err)
        if low_conf:
            st.warning(f"Low-confidence fields (< 0.85): {', '.join(low_conf)}")
        if not errors and not low_conf:
            st.info("No validation errors or low-confidence fields.")

        st.markdown("**Edit Extracted Fields**")
        vendor_name = st.text_input(
            "vendor_name",
            value=_scalar_str_default(extraction, "vendor_name"),
            key=f"vendor_name_{selected_id}",
        )
        invoice_date = st.text_input(
            "invoice_date",
            value=_scalar_str_default(extraction, "invoice_date"),
            key=f"invoice_date_{selected_id}",
        )
        invoice_number = st.text_input(
            "invoice_number",
            value=_scalar_str_default(extraction, "invoice_number"),
            key=f"invoice_number_{selected_id}",
        )
        tax_id = st.text_input(
            "tax_id",
            value=_scalar_str_default(extraction, "tax_id"),
            key=f"tax_id_{selected_id}",
        )

        num_col1, num_col2, num_col3 = st.columns(3)
        with num_col1:
            subtotal = st.number_input(
                "subtotal",
                value=_scalar_float_default(extraction, "subtotal"),
                step=0.01,
                format="%.2f",
                placeholder="None",
                key=f"subtotal_{selected_id}",
            )
        with num_col2:
            tax_amount = st.number_input(
                "tax_amount",
                value=_scalar_float_default(extraction, "tax_amount"),
                step=0.01,
                format="%.2f",
                placeholder="None",
                key=f"tax_amount_{selected_id}",
            )
        with num_col3:
            total_amount = st.number_input(
                "total_amount",
                value=_scalar_float_default(extraction, "total_amount"),
                step=0.01,
                format="%.2f",
                placeholder="None",
                key=f"total_amount_{selected_id}",
            )

        st.markdown("**line_items**")
        original_items: list[dict[str, Any]] = (
            (extraction.get("line_items") or {}).get("value") or []
        )
        items_df = pd.DataFrame(
            [
                {
                    "description": item.get("description", ""),
                    "quantity": item.get("quantity"),
                    "unit_price": item.get("unit_price"),
                    "total": item.get("total"),
                }
                for item in original_items
            ],
            columns=["description", "quantity", "unit_price", "total"],
        )
        edited_df = st.data_editor(
            items_df,
            width="stretch",
            num_rows="dynamic",
            hide_index=True,
            column_config={
                "description": st.column_config.TextColumn("Description"),
                "quantity": st.column_config.NumberColumn("Quantity", format="%.2f"),
                "unit_price": st.column_config.NumberColumn("Unit Price", format="%.2f"),
                "total": st.column_config.NumberColumn("Total", format="%.2f"),
            },
            key=f"line_items_{selected_id}",
        )

        force_approve = st.checkbox(
            "Force approve override (requires review note)",
            value=False,
            key=f"force_approve_{selected_id}",
        )
        review_note = st.text_input(
            "Review note",
            value=record.get("review_note") or "",
            placeholder="Explain override or reviewer adjustments...",
            key=f"review_note_{selected_id}",
        )

        if st.button("Re-validate & Approve", type="primary", key=f"submit_review_{selected_id}"):
            payload = {
                "vendor_name": vendor_name.strip() or None,
                "invoice_date": invoice_date.strip() or None,
                "invoice_number": invoice_number.strip() or None,
                "tax_id": tax_id.strip() or None,
                "subtotal": subtotal,
                "tax_amount": tax_amount,
                "total_amount": total_amount,
                "line_items": build_line_items_payload(edited_df, original_items),
                "force_approve": force_approve,
                "review_note": review_note.strip() or None,
            }
            try:
                resp = requests.put(
                    f"{API_BASE_URL}/invoices/{selected_id}/review",
                    json=payload,
                    timeout=30,
                )
                if not resp.ok:
                    st.error(f"Review submission failed: {_extract_error_detail(resp)}")
                else:
                    updated = resp.json()
                    if updated.get("status") == "APPROVED":
                        st.session_state["review_feedback"] = (
                            f"Invoice #{selected_id} approved and moved to Approved Invoices."
                        )
                        st.rerun()
                    else:
                        st.warning(
                            "Edits saved, but invoice still requires review (`NEEDS_REVIEW`):"
                        )
                        for err in updated.get("validation_errors") or []:
                            st.error(err)
                        remaining_low = updated.get("low_confidence_fields") or []
                        if remaining_low:
                            st.warning(
                                f"Low-confidence fields (< 0.85): {', '.join(remaining_low)}"
                            )
            except requests.RequestException as exc:
                st.error(f"Could not reach backend at {API_BASE_URL}: {exc}")


def _render_approved_tab() -> None:
    """Render Tab 3: Approved Invoices table and CSV export."""
    header_col, btn_col = st.columns([4, 1])
    with header_col:
        st.subheader("Approved Invoices")
    with btn_col:
        if st.button("Refresh Approved"):
            st.rerun()

    try:
        approved_records: list[dict[str, Any]] = _fetch_json("/invoices/approved")
    except (requests.RequestException, RuntimeError) as exc:
        st.error(f"Failed to load approved invoices from {API_BASE_URL}: {exc}")
        return

    if not approved_records:
        st.info("No finalized approved invoices yet.")
        return

    df = build_approved_dataframe(approved_records)
    st.dataframe(df, width="stretch", hide_index=True)

    csv_bytes = df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Download Approved Invoices CSV",
        data=csv_bytes,
        file_name="approved_invoices.csv",
        mime="text/csv",
    )


def main() -> None:
    """Entry point for the Streamlit Invoice Review application."""
    st.set_page_config(page_title="Invoice Review Dashboard", layout="wide")
    st.title("Invoice Extractor & Human Review")

    upload_tab, review_tab, approved_tab = st.tabs(
        ["Upload Bill", "Review Queue", "Approved Invoices"]
    )
    with upload_tab:
        _render_upload_tab()
    with review_tab:
        _render_review_tab()
    with approved_tab:
        _render_approved_tab()


if __name__ == "__main__":
    main()
