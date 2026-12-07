"""Generate 15 synthetic invoice PNGs and ground_truth.json in data/eval_bills/."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import random
from typing import Optional

from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont

PROJECT_ROOT = Path(__file__).resolve().parent.parent
EVAL_DIR = PROJECT_ROOT / "data" / "eval_bills"

_FONT_PATHS = {
    "sans": "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "sans_bold": "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "mono": "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    "serif": "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf",
    "serif_bold": "/usr/share/fonts/opentype/urw-base35/NimbusRoman-Bold.otf",
}


@dataclass(frozen=True)
class EvalLineItem:
    description: str
    quantity: Optional[float]
    unit_price: Optional[float]
    total: float


@dataclass(frozen=True)
class EvalBillSpec:
    filename: str
    layout: str
    vendor_name: str
    vendor_address: str
    invoice_date_iso: str
    printed_date: str
    invoice_number: str
    tax_id: Optional[str]
    tax_id_label: str
    currency: str
    line_items: tuple[EvalLineItem, ...]
    subtotal: float
    tax_label: str
    tax_amount: float
    total_amount: float
    is_noisy: bool = False
    expected_valid: bool = True
    expected_issues: tuple[str, ...] = ()
    accent_color: tuple[int, int, int] = (30, 64, 175)
    noise_profile: str = ""
    buyer_name: str = "Horizon Retail Operations Pvt Ltd"


def _load_font(style: str, size: int) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    path = _FONT_PATHS.get(style)
    if path and Path(path).is_file():
        return ImageFont.truetype(path, size=size)
    return ImageFont.load_default(size=size)


def _fmt_money(currency: str, amount: float) -> str:
    sign = "-" if amount < 0 else ""
    return f"{sign}{currency}{abs(amount):,.2f}"


def _fmt_num(val: Optional[float]) -> str:
    if val is None:
        return "-"
    if float(val).is_integer():
        return str(int(val))
    return f"{val:.2f}"


def _draw_right_aligned(
    draw: ImageDraw.ImageDraw,
    x_right: int,
    y: int,
    text: str,
    font: ImageFont.ImageFont | ImageFont.FreeTypeFont,
    fill: tuple[int, int, int],
) -> None:
    bbox = draw.textbbox((0, 0), text, font=font)
    text_w = bbox[2] - bbox[0]
    draw.text((x_right - text_w, y), text, font=font, fill=fill)


def _draw_centered(
    draw: ImageDraw.ImageDraw,
    center_x: int,
    y: int,
    text: str,
    font: ImageFont.ImageFont | ImageFont.FreeTypeFont,
    fill: tuple[int, int, int],
) -> None:
    bbox = draw.textbbox((0, 0), text, font=font)
    text_w = bbox[2] - bbox[0]
    draw.text((center_x - text_w // 2, y), text, font=font, fill=fill)


def _render_modern_corporate(spec: EvalBillSpec) -> Image.Image:
    width, height = 1050, 1380
    img = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(img)

    f_title = _load_font("sans_bold", 34)
    f_h2 = _load_font("sans_bold", 22)
    f_body = _load_font("sans", 18)
    f_bold = _load_font("sans_bold", 18)
    f_small = _load_font("sans", 15)

    # Top accent banner
    draw.rectangle((0, 0, width, 155), fill=spec.accent_color)
    draw.text((55, 36), spec.vendor_name, font=f_title, fill=(255, 255, 255))
    draw.text((55, 86), spec.vendor_address, font=f_small, fill=(226, 232, 240))
    _draw_right_aligned(draw, width - 55, 44, "TAX INVOICE", f_h2, (255, 255, 255))

    # Metadata cards
    y_meta = 190
    draw.rectangle((55, y_meta, 520, y_meta + 135), fill=(248, 250, 252), outline=(226, 232, 240))
    draw.text((75, y_meta + 16), "BILL TO", font=f_bold, fill=(71, 85, 105))
    draw.text((75, y_meta + 48), spec.buyer_name, font=f_body, fill=(15, 23, 42))
    if spec.tax_id:
        draw.text(
            (75, y_meta + 88),
            f"Vendor {spec.tax_id_label}: {spec.tax_id}",
            font=f_bold,
            fill=(15, 23, 42),
        )

    draw.rectangle((555, y_meta, width - 55, y_meta + 135), fill=(248, 250, 252), outline=(226, 232, 240))
    draw.text((575, y_meta + 20), "Invoice Number:", font=f_body, fill=(71, 85, 105))
    _draw_right_aligned(draw, width - 75, y_meta + 20, spec.invoice_number, f_bold, (15, 23, 42))
    draw.text((575, y_meta + 62), "Invoice Date:", font=f_body, fill=(71, 85, 105))
    _draw_right_aligned(draw, width - 75, y_meta + 62, spec.printed_date, f_bold, (15, 23, 42))

    # Items table header
    y = 370
    draw.rectangle((55, y, width - 55, y + 48), fill=spec.accent_color)
    draw.text((75, y + 13), "Description", font=f_bold, fill=(255, 255, 255))
    _draw_right_aligned(draw, 635, y + 13, "Qty", f_bold, (255, 255, 255))
    _draw_right_aligned(draw, 800, y + 13, "Unit Price", f_bold, (255, 255, 255))
    _draw_right_aligned(draw, width - 75, y + 13, "Total", f_bold, (255, 255, 255))
    y += 48

    for idx, item in enumerate(spec.line_items):
        row_bg = (248, 250, 252) if idx % 2 == 1 else (255, 255, 255)
        draw.rectangle((55, y, width - 55, y + 54), fill=row_bg, outline=(226, 232, 240))
        draw.text((75, y + 16), item.description, font=f_body, fill=(15, 23, 42))
        _draw_right_aligned(draw, 635, y + 16, _fmt_num(item.quantity), f_body, (51, 65, 85))
        price_str = _fmt_money(spec.currency, item.unit_price) if item.unit_price is not None else "-"
        _draw_right_aligned(draw, 800, y + 16, price_str, f_body, (51, 65, 85))
        _draw_right_aligned(draw, width - 75, y + 16, _fmt_money(spec.currency, item.total), f_bold, (15, 23, 42))
        y += 54

    # Totals summary
    y += 40
    box_left = 560
    draw.rectangle((box_left, y, width - 55, y + 190), fill=(248, 250, 252), outline=(203, 213, 225))
    draw.text((box_left + 20, y + 22), "Subtotal", font=f_body, fill=(51, 65, 85))
    _draw_right_aligned(draw, width - 75, y + 22, _fmt_money(spec.currency, spec.subtotal), f_bold, (15, 23, 42))

    draw.text((box_left + 20, y + 66), spec.tax_label, font=f_body, fill=(51, 65, 85))
    _draw_right_aligned(draw, width - 75, y + 66, _fmt_money(spec.currency, spec.tax_amount), f_bold, (15, 23, 42))

    draw.line((box_left + 20, y + 112, width - 75, y + 112), fill=spec.accent_color, width=2)
    draw.text((box_left + 20, y + 132), "Total Amount", font=f_h2, fill=spec.accent_color)
    _draw_right_aligned(draw, width - 75, y + 132, _fmt_money(spec.currency, spec.total_amount), f_h2, spec.accent_color)

    draw.text((55, height - 80), "Thank you for your business. Computer-generated invoice.", font=f_small, fill=(100, 116, 139))
    return img


def _render_classic_boxed(spec: EvalBillSpec) -> Image.Image:
    width, height = 1050, 1400
    img = Image.new("RGB", (width, height), (253, 252, 248))
    draw = ImageDraw.Draw(img)

    f_title = _load_font("serif_bold", 32)
    f_h2 = _load_font("sans_bold", 21)
    f_body = _load_font("sans", 18)
    f_bold = _load_font("sans_bold", 18)
    f_small = _load_font("sans", 15)

    # Outer border
    draw.rectangle((40, 40, width - 40, height - 40), outline=(30, 41, 59), width=3)
    draw.rectangle((40, 40, width - 40, 105), fill=(241, 245, 249), outline=(30, 41, 59), width=2)
    _draw_centered(draw, width // 2, 58, "TAX INVOICE", f_h2, (15, 23, 42))

    # Seller & Invoice info grid
    draw.rectangle((40, 105, 560, 290), outline=(30, 41, 59), width=2)
    draw.text((62, 125), spec.vendor_name, font=f_title, fill=(15, 23, 42))
    draw.text((62, 175), spec.vendor_address, font=f_small, fill=(51, 65, 85))
    if spec.tax_id:
        draw.text((62, 225), f"{spec.tax_id_label}: {spec.tax_id}", font=f_bold, fill=(15, 23, 42))

    draw.rectangle((560, 105, width - 40, 290), outline=(30, 41, 59), width=2)
    draw.text((582, 128), f"Invoice No: {spec.invoice_number}", font=f_bold, fill=(15, 23, 42))
    draw.text((582, 168), f"Invoice Date: {spec.printed_date}", font=f_body, fill=(15, 23, 42))
    draw.text((582, 210), f"Billed To: {spec.buyer_name}", font=f_small, fill=(51, 65, 85))

    # Grid table
    y = 320
    cols = (40, 110, 560, 680, 845, width - 40)
    draw.rectangle((cols[0], y, cols[-1], y + 48), fill=(226, 232, 240), outline=(30, 41, 59), width=2)
    draw.text((cols[0] + 18, y + 14), "#", font=f_bold, fill=(15, 23, 42))
    draw.text((cols[1] + 15, y + 14), "Item & Description", font=f_bold, fill=(15, 23, 42))
    _draw_right_aligned(draw, cols[3] - 15, y + 14, "Qty", f_bold, (15, 23, 42))
    _draw_right_aligned(draw, cols[4] - 15, y + 14, "Rate", f_bold, (15, 23, 42))
    _draw_right_aligned(draw, cols[5] - 15, y + 14, "Amount", f_bold, (15, 23, 42))
    y += 48

    for idx, item in enumerate(spec.line_items, start=1):
        row_h = 56
        draw.rectangle((cols[0], y, cols[-1], y + row_h), outline=(71, 85, 105), width=1)
        for cx in cols[1:-1]:
            draw.line((cx, y, cx, y + row_h), fill=(71, 85, 105), width=1)
        draw.text((cols[0] + 18, y + 17), str(idx), font=f_body, fill=(15, 23, 42))
        draw.text((cols[1] + 15, y + 17), item.description, font=f_body, fill=(15, 23, 42))
        _draw_right_aligned(draw, cols[3] - 15, y + 17, _fmt_num(item.quantity), f_body, (15, 23, 42))
        rate_str = _fmt_money(spec.currency, item.unit_price) if item.unit_price is not None else "-"
        _draw_right_aligned(draw, cols[4] - 15, y + 17, rate_str, f_body, (15, 23, 42))
        _draw_right_aligned(draw, cols[5] - 15, y + 17, _fmt_money(spec.currency, item.total), f_bold, (15, 23, 42))
        y += row_h

    # Summary box
    y += 45
    draw.rectangle((560, y, width - 40, y + 185), outline=(30, 41, 59), width=2)
    draw.text((585, y + 22), "Sub Total", font=f_body, fill=(51, 65, 85))
    _draw_right_aligned(draw, width - 60, y + 22, _fmt_money(spec.currency, spec.subtotal), f_bold, (15, 23, 42))

    draw.text((585, y + 66), spec.tax_label, font=f_body, fill=(51, 65, 85))
    _draw_right_aligned(draw, width - 60, y + 66, _fmt_money(spec.currency, spec.tax_amount), f_bold, (15, 23, 42))

    draw.rectangle((560, y + 115, width - 40, y + 185), fill=(241, 245, 249), outline=(30, 41, 59), width=2)
    draw.text((585, y + 136), "Grand Total", font=f_h2, fill=(15, 23, 42))
    _draw_right_aligned(draw, width - 60, y + 136, _fmt_money(spec.currency, spec.total_amount), f_h2, (15, 23, 42))

    draw.text((62, height - 110), "Authorized Signatory", font=f_bold, fill=(51, 65, 85))
    draw.text((62, height - 80), "Subject to local jurisdiction. E. & O.E.", font=f_small, fill=(100, 116, 139))
    return img


def _render_minimalist_studio(spec: EvalBillSpec) -> Image.Image:
    width, height = 1000, 1320
    img = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(img)

    f_title = _load_font("sans_bold", 30)
    f_h2 = _load_font("sans_bold", 22)
    f_body = _load_font("sans", 18)
    f_bold = _load_font("sans_bold", 18)
    f_small = _load_font("sans", 15)

    draw.text((70, 70), spec.vendor_name, font=f_title, fill=(17, 24, 39))
    draw.text((70, 115), spec.vendor_address, font=f_small, fill=(107, 114, 128))
    if spec.tax_id:
        draw.text((70, 145), f"{spec.tax_id_label}: {spec.tax_id}", font=f_bold, fill=(55, 65, 81))

    _draw_right_aligned(draw, width - 70, 70, "INVOICE", f_title, spec.accent_color)
    _draw_right_aligned(draw, width - 70, 116, f"No: {spec.invoice_number}", f_bold, (17, 24, 39))
    _draw_right_aligned(draw, width - 70, 148, f"Date: {spec.printed_date}", f_body, (75, 85, 99))

    draw.line((70, 210, width - 70, 210), fill=(229, 231, 235), width=2)
    draw.text((70, 232), f"Prepared for: {spec.buyer_name}", font=f_body, fill=(55, 65, 81))

    y = 310
    draw.text((70, y), "ITEM", font=f_small, fill=(107, 114, 128))
    _draw_right_aligned(draw, 610, y, "QTY", f_small, (107, 114, 128))
    _draw_right_aligned(draw, 765, y, "PRICE", f_small, (107, 114, 128))
    _draw_right_aligned(draw, width - 70, y, "TOTAL", f_small, (107, 114, 128))
    y += 32
    draw.line((70, y, width - 70, y), fill=(17, 24, 39), width=2)
    y += 16

    for item in spec.line_items:
        draw.text((70, y), item.description, font=f_body, fill=(17, 24, 39))
        _draw_right_aligned(draw, 610, y, _fmt_num(item.quantity), f_body, (75, 85, 99))
        rate_str = _fmt_money(spec.currency, item.unit_price) if item.unit_price is not None else "-"
        _draw_right_aligned(draw, 765, y, rate_str, f_body, (75, 85, 99))
        _draw_right_aligned(draw, width - 70, y, _fmt_money(spec.currency, item.total), f_bold, (17, 24, 39))
        y += 44
        draw.line((70, y, width - 70, y), fill=(243, 244, 246), width=1)
        y += 18

    y += 35
    draw.text((590, y), "Subtotal", font=f_body, fill=(75, 85, 99))
    _draw_right_aligned(draw, width - 70, y, _fmt_money(spec.currency, spec.subtotal), f_bold, (17, 24, 39))
    y += 40
    draw.text((590, y), spec.tax_label, font=f_body, fill=(75, 85, 99))
    _draw_right_aligned(draw, width - 70, y, _fmt_money(spec.currency, spec.tax_amount), f_bold, (17, 24, 39))
    y += 42
    draw.line((590, y, width - 70, y), fill=(17, 24, 39), width=2)
    y += 18
    draw.text((590, y), "Amount Due", font=f_h2, fill=spec.accent_color)
    _draw_right_aligned(draw, width - 70, y, _fmt_money(spec.currency, spec.total_amount), f_h2, spec.accent_color)
    return img


def _render_thermal_receipt(spec: EvalBillSpec) -> Image.Image:
    width, height = 640, 1180
    img = Image.new("RGB", (width, height), (250, 250, 247))
    draw = ImageDraw.Draw(img)

    f_title = _load_font("mono", 24)
    f_body = _load_font("mono", 17)
    f_small = _load_font("mono", 15)

    cx = width // 2
    y = 48
    _draw_centered(draw, cx, y, spec.vendor_name.upper(), f_title, (20, 20, 20))
    y += 38
    _draw_centered(draw, cx, y, spec.vendor_address, f_small, (60, 60, 60))
    y += 30
    if spec.tax_id:
        _draw_centered(draw, cx, y, f"{spec.tax_id_label}: {spec.tax_id}", f_body, (20, 20, 20))
        y += 30

    sep = "-" * 48
    _draw_centered(draw, cx, y, sep, f_body, (80, 80, 80))
    y += 30
    draw.text((48, y), f"Receipt #: {spec.invoice_number}", font=f_body, fill=(20, 20, 20))
    y += 28
    draw.text((48, y), f"Date     : {spec.printed_date}", font=f_body, fill=(20, 20, 20))
    y += 30
    _draw_centered(draw, cx, y, sep, f_body, (80, 80, 80))
    y += 32

    draw.text((48, y), "ITEM                  QTY     AMOUNT", font=f_small, fill=(40, 40, 40))
    y += 30
    for item in spec.line_items:
        draw.text((48, y), item.description[:28], font=f_body, fill=(20, 20, 20))
        y += 24
        qty_str = f"{_fmt_num(item.quantity)} x {_fmt_money(spec.currency, item.unit_price)}" if item.unit_price is not None else "Adjustment"
        draw.text((64, y), qty_str, font=f_small, fill=(70, 70, 70))
        _draw_right_aligned(draw, width - 48, y - 4, _fmt_money(spec.currency, item.total), f_body, (20, 20, 20))
        y += 36

    _draw_centered(draw, cx, y, sep, f_body, (80, 80, 80))
    y += 32
    draw.text((48, y), "SUBTOTAL", font=f_body, fill=(20, 20, 20))
    _draw_right_aligned(draw, width - 48, y, _fmt_money(spec.currency, spec.subtotal), f_body, (20, 20, 20))
    y += 32
    draw.text((48, y), spec.tax_label, font=f_body, fill=(20, 20, 20))
    _draw_right_aligned(draw, width - 48, y, _fmt_money(spec.currency, spec.tax_amount), f_body, (20, 20, 20))
    y += 36
    _draw_centered(draw, cx, y, "=" * 48, f_body, (20, 20, 20))
    y += 30
    draw.text((48, y), "TOTAL PAID", font=f_title, fill=(10, 10, 10))
    _draw_right_aligned(draw, width - 48, y, _fmt_money(spec.currency, spec.total_amount), f_title, (10, 10, 10))
    y += 70
    _draw_centered(draw, cx, y, "*** THANK YOU VISIT AGAIN ***", f_small, (70, 70, 70))
    return img


def _render_wholesale_ledger(spec: EvalBillSpec) -> Image.Image:
    width, height = 1120, 1340
    img = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(img)

    f_title = _load_font("sans_bold", 30)
    f_h2 = _load_font("sans_bold", 20)
    f_body = _load_font("sans", 17)
    f_bold = _load_font("sans_bold", 17)
    f_small = _load_font("sans", 14)

    # Side accent bar
    draw.rectangle((0, 0, 22, height), fill=spec.accent_color)
    draw.text((60, 52), spec.vendor_name, font=f_title, fill=spec.accent_color)
    draw.text((60, 96), spec.vendor_address, font=f_small, fill=(71, 85, 105))
    if spec.tax_id:
        draw.text((60, 124), f"{spec.tax_id_label}: {spec.tax_id}", font=f_bold, fill=(15, 23, 42))

    draw.rectangle((720, 50, width - 50, 165), fill=(241, 245, 249), outline=spec.accent_color, width=2)
    draw.text((740, 65), "WHOLESALE BILL", font=f_h2, fill=spec.accent_color)
    draw.text((740, 100), f"Bill No : {spec.invoice_number}", font=f_bold, fill=(15, 23, 42))
    draw.text((740, 130), f"Date    : {spec.printed_date}", font=f_body, fill=(15, 23, 42))

    draw.text((60, 195), f"Consignee: {spec.buyer_name}", font=f_bold, fill=(30, 41, 59))

    y = 250
    draw.rectangle((60, y, width - 50, y + 44), fill=(30, 41, 59))
    draw.text((78, y + 12), "Sr.", font=f_bold, fill=(255, 255, 255))
    draw.text((140, y + 12), "Particulars", font=f_bold, fill=(255, 255, 255))
    _draw_right_aligned(draw, 690, y + 12, "Qty", f_bold, (255, 255, 255))
    _draw_right_aligned(draw, 860, y + 12, "Unit Rate", f_bold, (255, 255, 255))
    _draw_right_aligned(draw, width - 68, y + 12, "Line Total", f_bold, (255, 255, 255))
    y += 44

    for idx, item in enumerate(spec.line_items, start=1):
        draw.rectangle((60, y, width - 50, y + 52), outline=(203, 213, 225), width=1)
        draw.text((78, y + 15), str(idx), font=f_body, fill=(51, 65, 85))
        draw.text((140, y + 15), item.description, font=f_body, fill=(15, 23, 42))
        _draw_right_aligned(draw, 690, y + 15, _fmt_num(item.quantity), f_body, (51, 65, 85))
        rate_str = _fmt_money(spec.currency, item.unit_price) if item.unit_price is not None else "-"
        _draw_right_aligned(draw, 860, y + 15, rate_str, f_body, (51, 65, 85))
        _draw_right_aligned(draw, width - 68, y + 15, _fmt_money(spec.currency, item.total), f_bold, (15, 23, 42))
        y += 52

    y += 40
    draw.rectangle((650, y, width - 50, y + 175), outline=(30, 41, 59), width=2)
    draw.text((675, y + 20), "Taxable Subtotal", font=f_body, fill=(51, 65, 85))
    _draw_right_aligned(draw, width - 68, y + 20, _fmt_money(spec.currency, spec.subtotal), f_bold, (15, 23, 42))
    draw.text((675, y + 60), spec.tax_label, font=f_body, fill=(51, 65, 85))
    _draw_right_aligned(draw, width - 68, y + 60, _fmt_money(spec.currency, spec.tax_amount), f_bold, (15, 23, 42))
    draw.rectangle((650, y + 108, width - 50, y + 175), fill=spec.accent_color)
    draw.text((675, y + 129), "Net Payable", font=f_h2, fill=(255, 255, 255))
    _draw_right_aligned(draw, width - 68, y + 129, _fmt_money(spec.currency, spec.total_amount), f_h2, (255, 255, 255))
    return img


def _apply_noise(img: Image.Image, profile: str, rng: random.Random) -> Image.Image:
    """Apply realistic scan/print degradation to noisy evaluation bills."""
    noisy = img.copy()
    width, height = noisy.size

    if profile == "thermal_skew_speckle":
        noisy = ImageEnhance.Contrast(noisy).enhance(0.68)
        noisy = noisy.filter(ImageFilter.GaussianBlur(radius=0.7))
        noisy = noisy.rotate(-2.4, expand=True, fillcolor=(232, 230, 224))
    elif profile == "scanline_low_contrast":
        draw = ImageDraw.Draw(noisy)
        for y in range(60, height, 42):
            draw.line((0, y, width, y), fill=(215, 215, 215), width=2)
        noisy = ImageEnhance.Contrast(noisy).enhance(0.62)
        noisy = noisy.rotate(2.1, expand=True, fillcolor=(240, 240, 236))
    elif profile == "blur_smudge_skew":
        overlay = Image.new("RGBA", (width, height), (0, 0, 0, 0))
        overlay_draw = ImageDraw.Draw(overlay)
        overlay_draw.ellipse(
            (width - 360, 140, width - 90, 410),
            outline=(180, 130, 80, 95),
            width=14,
        )
        overlay_draw.ellipse(
            (width - 350, 150, width - 100, 400),
            outline=(205, 165, 115, 70),
            width=6,
        )
        noisy = Image.alpha_composite(noisy.convert("RGBA"), overlay).convert("RGB")
        noisy = noisy.filter(ImageFilter.GaussianBlur(radius=1.05))
        noisy = ImageEnhance.Contrast(noisy).enhance(0.74)
        noisy = noisy.rotate(-1.8, expand=True, fillcolor=(238, 236, 230))

    # Add light salt-and-pepper paper speckle
    px = noisy.load()
    n_w, n_h = noisy.size
    for _ in range(int(n_w * n_h * 0.006)):
        x = rng.randrange(n_w)
        y = rng.randrange(n_h)
        shade = rng.choice((130, 155, 245))
        px[x, y] = (shade, shade, shade)

    return noisy


_RENDERERS = {
    "modern_corporate": _render_modern_corporate,
    "classic_boxed": _render_classic_boxed,
    "minimalist_studio": _render_minimalist_studio,
    "thermal_receipt": _render_thermal_receipt,
    "wholesale_ledger": _render_wholesale_ledger,
}


def build_eval_specs() -> list[EvalBillSpec]:
    """Define the 15 synthetic invoice specifications (12 valid + 3 noisy/hard)."""
    return [
        EvalBillSpec(
            filename="eval_01_apex_cloud.png",
            layout="modern_corporate",
            vendor_name="Apex Cloud Solutions Pvt Ltd",
            vendor_address="42 MG Road, Bengaluru 560001",
            invoice_date_iso="2026-10-15",
            printed_date="2026-10-15",
            invoice_number="INV-2026-0101",
            tax_id="29AABCA1234D1Z5",
            tax_id_label="GSTIN",
            currency="₹",
            line_items=(
                EvalLineItem("Cloud Compute Cluster (Monthly)", 2.0, 12500.0, 25000.0),
                EvalLineItem("Managed PostgreSQL Storage", 1.0, 4000.0, 4000.0),
                EvalLineItem("Dedicated Static IP Block", 4.0, 250.0, 1000.0),
            ),
            subtotal=30000.0,
            tax_label="GST (18%)",
            tax_amount=5400.0,
            total_amount=35400.0,
            accent_color=(30, 64, 175),
        ),
        EvalBillSpec(
            filename="eval_02_bharat_hardware.png",
            layout="classic_boxed",
            vendor_name="Bharat Industrial Hardware",
            vendor_address="Plot 18 MIDC, Pune 411026",
            invoice_date_iso="2026-09-12",
            printed_date="12/09/2026",
            invoice_number="BIH-8842",
            tax_id="27AADCS8765M1ZV",
            tax_id_label="GSTIN",
            currency="₹",
            line_items=(
                EvalLineItem("Stainless Steel Fasteners Box", 10.0, 350.0, 3500.0),
                EvalLineItem("Industrial Torque Wrench", 2.0, 1800.0, 3600.0),
                EvalLineItem("Safety Gloves (Pack of 12)", 3.0, 400.0, 1200.0),
                EvalLineItem("Trade Volume Discount (-500)", 1.0, -500.0, -500.0),
            ),
            subtotal=7800.0,
            tax_label="IGST (18%)",
            tax_amount=1404.0,
            total_amount=9204.0,
        ),
        EvalBillSpec(
            filename="eval_03_pixel_studio.png",
            layout="minimalist_studio",
            vendor_name="PixelCraft Design Studio",
            vendor_address="88 Connaught Place, New Delhi 110001",
            invoice_date_iso="2026-10-24",
            printed_date="Oct 24, 2026",
            invoice_number="PCS-2026-44",
            tax_id="07AAACH7409R1Z2",
            tax_id_label="GSTIN",
            currency="₹",
            line_items=(
                EvalLineItem("UI/UX Wireframe Sprint", 1.0, 18000.0, 18000.0),
                EvalLineItem("Design System Tokens & Icons", 1.0, 7000.0, 7000.0),
            ),
            subtotal=25000.0,
            tax_label="GST (18%)",
            tax_amount=4500.0,
            total_amount=29500.0,
            accent_color=(15, 118, 110),
        ),
        EvalBillSpec(
            filename="eval_04_spice_garden_pos.png",
            layout="thermal_receipt",
            vendor_name="Spice Garden Kitchen",
            vendor_address="14 Anna Salai, Chennai 600002",
            invoice_date_iso="2026-11-03",
            printed_date="2026/11/03",
            invoice_number="POS-99104",
            tax_id="33AAACB2894G1Z8",
            tax_id_label="GSTIN",
            currency="₹",
            line_items=(
                EvalLineItem("Masala Dosa Platter", 3.0, 180.0, 540.0),
                EvalLineItem("Paneer Tikka Masala", 2.0, 320.0, 640.0),
                EvalLineItem("Filter Coffee", 4.0, 60.0, 240.0),
                EvalLineItem("Loyalty Coupon Discount", None, None, -120.0),
            ),
            subtotal=1300.0,
            tax_label="GST (5%)",
            tax_amount=65.0,
            total_amount=1365.0,
        ),
        EvalBillSpec(
            filename="eval_05_deccan_logistics.png",
            layout="wholesale_ledger",
            vendor_name="Deccan Freight & Logistics",
            vendor_address="NH-48 Hub, Ahmedabad 380015",
            invoice_date_iso="2026-11-05",
            printed_date="05-Nov-2026",
            invoice_number="DFL/26/771",
            tax_id="24AABCU9603R1ZM",
            tax_id_label="GSTIN",
            currency="₹",
            line_items=(
                EvalLineItem("Interstate Pallet Freight", 4.0, 2200.0, 8800.0),
                EvalLineItem("Cold Chain Packaging", 6.0, 450.0, 2700.0),
                EvalLineItem("Warehouse Handling Fee", 1.0, 1500.0, 1500.0),
                EvalLineItem("GPS Transit Insurance", 1.0, 600.0, 600.0),
                EvalLineItem("Fuel Surcharge", 1.0, 400.0, 400.0),
            ),
            subtotal=14000.0,
            tax_label="GST (12%)",
            tax_amount=1680.0,
            total_amount=15680.0,
            accent_color=(180, 83, 9),
        ),
        EvalBillSpec(
            filename="eval_06_nordic_saas.png",
            layout="minimalist_studio",
            vendor_name="Nordic Analytics GmbH",
            vendor_address="Friedrichstrasse 95, Berlin",
            invoice_date_iso="2026-08-19",
            printed_date="2026-08-19",
            invoice_number="EU-2026-309",
            tax_id="DE123456789",
            tax_id_label="VAT ID",
            currency="$",
            line_items=(
                EvalLineItem("Team Analytics Seats", 5.0, 49.0, 245.0),
                EvalLineItem("Data Warehouse Connector", 1.0, 100.0, 100.0),
                EvalLineItem("Startup Partner Discount", 1.0, -45.0, -45.0),
            ),
            subtotal=300.0,
            tax_label="VAT (19%)",
            tax_amount=57.0,
            total_amount=357.0,
            accent_color=(67, 56, 202),
        ),
        EvalBillSpec(
            filename="eval_07_sunrise_pharma.png",
            layout="classic_boxed",
            vendor_name="Sunrise Medical Distributors",
            vendor_address="22 Park Street, Kolkata 700016",
            invoice_date_iso="2026-07-28",
            printed_date="2026-07-28",
            invoice_number="SMD-5519",
            tax_id="19AAACP3682N1Z4",
            tax_id_label="GSTIN",
            currency="₹",
            line_items=(
                EvalLineItem("Surgical Masks (Box of 100)", 8.0, 250.0, 2000.0),
                EvalLineItem("Hand Sanitizer 5L Can", 4.0, 650.0, 2600.0),
                EvalLineItem("Digital Infrared Thermometer", 2.0, 1200.0, 2400.0),
                EvalLineItem("Sterile Gauze Rolls", 10.0, 80.0, 800.0),
                EvalLineItem("First Aid Kit Refill", 2.0, 600.0, 1200.0),
            ),
            subtotal=9000.0,
            tax_label="GST (12%)",
            tax_amount=1080.0,
            total_amount=10080.0,
        ),
        EvalBillSpec(
            filename="eval_08_metro_office_mart.png",
            layout="modern_corporate",
            vendor_name="Metro Office Mart",
            vendor_address="Sector 18, Gurugram 122015",
            invoice_date_iso="2026-09-30",
            printed_date="2026-09-30",
            invoice_number="MOM-2026-812",
            tax_id="06AABCT3518Q1Z1",
            tax_id_label="GSTIN",
            currency="₹",
            line_items=(
                EvalLineItem("A4 Copier Paper Ream (Box)", 5.0, 1100.0, 5500.0),
                EvalLineItem("Laser Printer Toner Cartridge", 2.0, 2400.0, 4800.0),
                EvalLineItem("Ergonomic Desk Lamp", 1.0, 1950.0, 1950.0),
                EvalLineItem("Corporate Rebate", None, None, -250.0),
            ),
            subtotal=12000.0,
            tax_label="GST (18%)",
            tax_amount=2160.0,
            total_amount=14160.0,
            accent_color=(22, 101, 52),
        ),
        EvalBillSpec(
            filename="eval_09_cascade_consulting.png",
            layout="modern_corporate",
            vendor_name="Cascade Advisory LLC",
            vendor_address="500 Pine Street, Seattle, WA",
            invoice_date_iso="2026-11-18",
            printed_date="Nov 18, 2026",
            invoice_number="CAC-1104",
            tax_id="12-3456789",
            tax_id_label="EIN",
            currency="$",
            line_items=(
                EvalLineItem("Security Architecture Audit", 12.0, 150.0, 1800.0),
                EvalLineItem("SOC2 Readiness Workshop", 4.0, 150.0, 600.0),
            ),
            subtotal=2400.0,
            tax_label="Sales Tax (8.25%)",
            tax_amount=198.0,
            total_amount=2598.0,
            accent_color=(51, 65, 85),
        ),
        EvalBillSpec(
            filename="eval_10_greenleaf_grocers.png",
            layout="thermal_receipt",
            vendor_name="Greenleaf Fresh Mart",
            vendor_address="9 Indiranagar, Bengaluru 560038",
            invoice_date_iso="2026-11-25",
            printed_date="2026-11-25",
            invoice_number="GFM-4082",
            tax_id=None,
            tax_id_label="GSTIN",
            currency="₹",
            line_items=(
                EvalLineItem("Organic Basmati Rice 5kg", 1.0, 540.0, 540.0),
                EvalLineItem("Cold Pressed Groundnut Oil", 2.0, 320.0, 640.0),
                EvalLineItem("Farm Fresh Apples 2kg", 1.0, 260.0, 260.0),
                EvalLineItem("Almonds Pack 500g", 1.0, 460.0, 460.0),
                EvalLineItem("Reusable Bag Credit", None, None, -100.0),
            ),
            subtotal=1800.0,
            tax_label="GST (5%)",
            tax_amount=90.0,
            total_amount=1890.0,
        ),
        EvalBillSpec(
            filename="eval_11_velvet_roasters.png",
            layout="wholesale_ledger",
            vendor_name="Velvet Bean Coffee Roasters",
            vendor_address="Jubilee Hills, Hyderabad 500033",
            invoice_date_iso="2026-06-14",
            printed_date="2026-06-14",
            invoice_number="VBR-2026-098",
            tax_id="36AAACW3775F1Z9",
            tax_id_label="GSTIN",
            currency="₹",
            line_items=(
                EvalLineItem("Single Origin Arabica 1kg", 6.0, 950.0, 5700.0),
                EvalLineItem("Espresso Blend 1kg", 4.0, 800.0, 3200.0),
                EvalLineItem("Commercial Paper Filters", 5.0, 280.0, 1400.0),
                EvalLineItem("Bulk Roaster Discount", 1.0, -300.0, -300.0),
            ),
            subtotal=10000.0,
            tax_label="GST (18%)",
            tax_amount=1800.0,
            total_amount=11800.0,
            accent_color=(120, 53, 15),
        ),
        EvalBillSpec(
            filename="eval_12_kaveri_textiles.png",
            layout="classic_boxed",
            vendor_name="Kaveri Handloom Textiles",
            vendor_address="45 Commercial Street, Bengaluru 560001",
            invoice_date_iso="2026-11-29",
            printed_date="29-Nov-2026",
            invoice_number="KHT-7731",
            tax_id="29AAACF4321H1Z7",
            tax_id_label="GSTIN",
            currency="₹",
            line_items=(
                EvalLineItem("Pure Cotton Kurta Fabric (m)", 5.0, 245.5, 1227.5),
                EvalLineItem("Handwoven Silk Stole", 2.0, 850.25, 1700.5),
                EvalLineItem("Linen Table Runner", 1.0, 672.0, 672.0),
            ),
            subtotal=3600.0,
            tax_label="GST (5%)",
            tax_amount=180.0,
            total_amount=3780.0,
        ),
        # 3 intentionally noisy / hard bills expected to be caught by validation (NEEDS_REVIEW)
        EvalBillSpec(
            filename="eval_13_noisy_math_error.png",
            layout="thermal_receipt",
            vendor_name="Express Auto Spares",
            vendor_address="77 Grant Road, Mumbai 400007",
            invoice_date_iso="2026-11-10",
            printed_date="2026-11-10",
            invoice_number="EAS-3309",
            tax_id="27AABCA9988K1Z3",
            tax_id_label="GSTIN",
            currency="₹",
            line_items=(
                EvalLineItem("Synthetic Engine Oil 4L", 1.0, 850.0, 850.0),
                EvalLineItem("Oil Filter Cartridge", 1.0, 250.0, 250.0),
                EvalLineItem("Washer Fluid 1L", 1.0, 100.0, 100.0),
            ),
            subtotal=1200.0,
            tax_label="GST (18%)",
            tax_amount=216.0,
            total_amount=1516.0,  # Intentionally mismatched (1200 + 216 = 1416)
            is_noisy=True,
            expected_valid=False,
            expected_issues=("math_mismatch", "thermal_skew_speckle"),
            noise_profile="thermal_skew_speckle",
        ),
        EvalBillSpec(
            filename="eval_14_noisy_bad_gstin.png",
            layout="classic_boxed",
            vendor_name="Vanguard Electricals",
            vendor_address="19 Residency Road, Bengaluru 560025",
            invoice_date_iso="2026-10-08",
            printed_date="08/10/2026",
            invoice_number="VE-2026-619",
            tax_id="29ABCDE1234F1X5",  # Intentionally invalid GSTIN ('X' instead of 'Z')
            tax_id_label="GSTIN",
            currency="₹",
            line_items=(
                EvalLineItem("MCB Circuit Breaker 32A", 4.0, 450.0, 1800.0),
                EvalLineItem("Copper Armoured Cable 20m", 1.0, 2200.0, 2200.0),
                EvalLineItem("Modular Switch Plate", 5.0, 200.0, 1000.0),
            ),
            subtotal=5000.0,
            tax_label="GST (18%)",
            tax_amount=900.0,
            total_amount=5900.0,
            is_noisy=True,
            expected_valid=False,
            expected_issues=("invalid_tax_id", "scanline_low_contrast"),
            noise_profile="scanline_low_contrast",
        ),
        EvalBillSpec(
            filename="eval_15_noisy_future_date.png",
            layout="modern_corporate",
            vendor_name="Solstice Events & Catering",
            vendor_address="31 Bandra West, Mumbai 400050",
            invoice_date_iso="2028-04-15",  # Intentionally in the future
            printed_date="2028-04-15",
            invoice_number="SEC-2028-012",
            tax_id="27AABCU9603R1ZV",
            tax_id_label="GSTIN",
            currency="₹",
            line_items=(
                EvalLineItem("Conference AV Package", 1.0, 15000.0, 15000.0),
                EvalLineItem("Executive Lunch Buffet", 25.0, 600.0, 15000.0),
            ),
            subtotal=30000.0,
            tax_label="GST (18%)",
            tax_amount=5400.0,
            total_amount=35400.0,
            is_noisy=True,
            expected_valid=False,
            expected_issues=("future_date", "blur_smudge_skew"),
            accent_color=(126, 34, 206),
            noise_profile="blur_smudge_skew",
        ),
    ]


def generate_eval_dataset(output_dir: Path = EVAL_DIR) -> Path:
    """Render all 15 synthetic invoice PNGs and write ground_truth.json."""
    output_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(42)
    specs = build_eval_specs()

    manifest_bills: list[dict[str, object]] = []
    for spec in specs:
        renderer = _RENDERERS[spec.layout]
        img = renderer(spec)
        if spec.is_noisy and spec.noise_profile:
            img = _apply_noise(img, spec.noise_profile, rng)

        img_path = output_dir / spec.filename
        img.save(img_path, format="PNG")

        manifest_bills.append(
            {
                "filename": spec.filename,
                "layout": spec.layout,
                "is_noisy": spec.is_noisy,
                "expected_valid": spec.expected_valid,
                "expected_issues": list(spec.expected_issues),
                "ground_truth": {
                    "vendor_name": spec.vendor_name,
                    "invoice_date": spec.invoice_date_iso,
                    "invoice_number": spec.invoice_number,
                    "tax_id": spec.tax_id,
                    "line_items": [
                        {
                            "description": item.description,
                            "quantity": item.quantity,
                            "unit_price": item.unit_price,
                            "total": item.total,
                        }
                        for item in spec.line_items
                    ],
                    "subtotal": spec.subtotal,
                    "tax_amount": spec.tax_amount,
                    "total_amount": spec.total_amount,
                },
            }
        )

    gt_path = output_dir / "ground_truth.json"
    payload = {
        "schema_version": "1.0",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "bill_count": len(manifest_bills),
        "bills": manifest_bills,
    }
    gt_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return gt_path


def main() -> int:
    """CLI entry point for generating the evaluation dataset."""
    gt_path = generate_eval_dataset(EVAL_DIR)
    print(f"Generated 15 evaluation bills and manifest at {gt_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
