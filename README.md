# Invoice Extractor & Human-in-the-Loop Review Pipeline

An end-to-end multimodal invoice extraction, deterministic validation, and human-in-the-loop (HITL) review system built with **Google Gemini Vision**, **Pydantic**, **PyMuPDF**, **SQLite**, **FastAPI**, and **Streamlit**.

---

## Why Deterministic Validation + Human-in-the-Loop Review?

Vision-language models excel at reading diverse invoice layouts without brittle OCR templates, but **AI extraction alone is not production-safe for financial workflows**:

- **Silent numeric errors & hallucinations:** A single misread digit in `subtotal`, `tax_amount`, or `total_amount` corrupts downstream accounting.
- **Real-world vendor defects:** Invoices themselves sometimes contain arithmetic discrepancies, future/invalid dates, or malformed tax identifiers (such as invalid Indian GSTINs).
- **Low-confidence regions:** Skewed scans, crumpled thermal receipts, or smudges can degrade OCR certainty on specific fields.

This project pairs **schema-constrained Gemini Vision extraction** (returning typed values, per-field confidence scores, and `[ymin, xmin, ymax, xmax]` bounding boxes) with **deterministic validation rules and SQLite database guards**. Clean invoices that pass all checks are auto-approved into `approved_invoices`; anything failing arithmetic, date, tax ID, required-field, or confidence checks (`< 0.85`) is routed to a `NEEDS_REVIEW` queue where a human reviewer inspects color-coded bounding boxes, edits values, and either re-validates or explicitly overrides with an audit note.

---

## Architecture & Pipeline Flow

```text
Document Upload (PDF / PNG / JPG)
        │
        ▼
Gemini Vision + Pydantic (app/extractor.py)
  • PyMuPDF renders PDF page 1 @ 200 DPI; Pillow fixes EXIF orientation
  • Retries transient 503/429 errors (2s, 4s) + fallback to gemini-3.5-flash
  • Extracts structured InvoiceExtraction (values, confidence, 0–1000 bboxes)
        │
        ▼
Deterministic Validator (app/validator.py)
  • Math check: sum(line_items) == subtotal (±0.02), subtotal + tax == total (±0.02)
  • Date check: valid calendar date, cannot be in the future
  • Tax ID check: Indian GSTIN regex & standard alphanumeric tax IDs
  • Required fields (vendor_name, invoice_date, total_amount) & confidence >= 0.85
        │
        ├──────────────────────────────┐
        │ APPROVED                     │ NEEDS_REVIEW
        ▼                              ▼
SQLite + FastAPI (app/database.py, app/main.py)
  • invoices table (status: APPROVED | NEEDS_REVIEW)
  • approved_invoices table protected by SQLite CHECK + triggers
        ▲                              │
        │   PUT /invoices/{id}/review  ▼
Streamlit Review UI (ui/review_app.py)
  • Upload Bill │ Review Queue (red/green bbox overlay + editor) │ Approved CSV
```

Interactive architecture diagrams are also included in [`docs/architecture.html`](docs/architecture.html) and [`docs/architecture-dark.html`](docs/architecture-dark.html).

### Key Components

| Component | Path | Responsibility |
| --- | --- | --- |
| **Multimodal Extractor** | [`app/extractor.py`](app/extractor.py) | Renders PDFs at 200 DPI via `pymupdf` and normalizes image orientation via Pillow; extracts [`InvoiceExtraction`](app/extractor.py) (`vendor_name`, `invoice_date`, `invoice_number`, `tax_id`, `line_items`, `subtotal`, `tax_amount`, `total_amount`) with retries (`2s`, `4s`) on `503`/`429` and automatic fallback from `gemini-3.5-flash-lite` to `gemini-3.5-flash`. |
| **Deterministic Validator** | [`app/validator.py`](app/validator.py) | Runs `Decimal`-precision math checks (`±0.02`), calendar/future date checks, Indian GSTIN (`^[0-9]{2}[A-Z]{5}[0-9]{4}[A-Z][1-9A-Z]Z[0-9A-Z]$`) and alphanumeric tax ID validation, required-field checks, and `< 0.85` confidence flagging. Runnable as a standalone CLI. |
| **SQLite Guardrails** | [`app/database.py`](app/database.py) | Stores all uploads in `invoices.db` (`invoices` and `approved_invoices` tables). Enforces via both Python re-validation and SQLite `CHECK` constraints / `BEFORE INSERT` & `BEFORE UPDATE` triggers that no failed invoice can enter `approved_invoices` without passing validation or receiving `force_approve=True` with a non-empty `review_note`. |
| **FastAPI Backend** | [`app/main.py`](app/main.py) | Saves uploads to `data/uploads/` and exposes `POST /invoices/upload`, `GET /invoices/review`, `GET /invoices/approved`, `GET /invoices/{invoice_id}/image` (PNG render for bounding-box alignment), and `PUT /invoices/{invoice_id}/review`. |
| **Streamlit Review UI** | [`ui/review_app.py`](ui/review_app.py) | Three-tab UI (**Upload Bill**, **Review Queue**, **Approved Invoices**) drawing red/green bounding boxes with `PIL.ImageDraw`, supporting inline field and `line_items` editing, `Re-validate & Approve`, force-approve overrides, and CSV export. |
| **Evaluation Suite** | [`scripts/generate_eval_set.py`](scripts/generate_eval_set.py), [`evaluate.py`](evaluate.py) | Generates 15 synthetic bills across 5 layouts (including 3 noisy/defective bills) with `ground_truth.json`, benchmarks field accuracy, auto-approval rate, validation catch rate, and latency, and writes `eval_results.json`. |

---

## Repository Structure

```text
bill_extracter/
├── app/
│   ├── extractor.py          # Gemini Vision extractor, PDF 200 DPI render, retry/fallback
│   ├── validator.py          # Deterministic validation rules & CLI runner
│   ├── database.py           # SQLite persistence & approval invariant triggers
│   └── main.py               # FastAPI endpoints & upload handling
├── ui/
│   └── review_app.py         # Streamlit dashboard with PIL bounding-box overlays
├── scripts/
│   └── generate_eval_set.py  # Synthetic 15-bill Pillow dataset generator
├── data/
│   └── eval_bills/           # 15 synthetic invoice PNGs + ground_truth.json
├── docs/
│   ├── architecture.html     # Interactive light-mode architecture diagram
│   └── architecture-dark.html# Interactive dark-mode architecture diagram
├── tests/
│   ├── test_extractor.py     # Retry, backoff, and fallback unit tests
│   ├── test_validator.py     # Math, date, GSTIN/tax ID, confidence, and CLI tests
│   ├── test_api.py           # FastAPI & SQLite trigger/guard integration tests
│   └── test_evaluate.py      # Dataset & evaluation metric tests
├── evaluate.py               # End-to-end benchmark runner
├── eval_results.json         # Recorded benchmark output
└── requirements.txt          # Pinned Python dependencies
```

---

## Local Setup & Run Instructions

### 1. Create Virtual Environment & Install Dependencies

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Configure Gemini API Key

Create a `.env` file in the project root with your Gemini API key:

```env
GEMINI_API_KEY=your_api_key_here
```

### 3. Run the FastAPI Backend

```bash
uvicorn app.main:app --reload
```

The API listens on `http://127.0.0.1:8000` (interactive OpenAPI docs at `http://127.0.0.1:8000/docs`).

### 4. Run the Streamlit Review Dashboard

In a second terminal (with `.venv` activated):

```bash
streamlit run ui/review_app.py
```

By default, the UI connects to `http://127.0.0.1:8000` (override with `INVOICE_API_URL` if needed).

### 5. Run CLI Extraction / Validation Directly

```bash
# Extract raw structured JSON from a PDF or image
python -m app.extractor data/eval_bills/eval_01_apex_cloud.png

# Extract + run deterministic validation
python -m app.validator data/eval_bills/eval_01_apex_cloud.png
```

### 6. Run Unit & API Tests

All unit and API integration tests use Python's built-in `unittest` module (with mocked Gemini responses so no API quota is consumed):

```bash
python -m unittest discover -s tests -v
```

### 7. Generate Evaluation Set & Run Benchmark

```bash
# Regenerate the 15 synthetic invoice PNGs and data/eval_bills/ground_truth.json
python scripts/generate_eval_set.py

# Run live extraction + validation across data/eval_bills/ and write eval_results.json
python evaluate.py
```

Optional flags: `python evaluate.py --model gemini-3.5-flash --limit 5 --output eval_results.json`.

---

## Evaluation Benchmark Results

The results below come directly from [`eval_results.json`](eval_results.json), evaluated on **15 synthetic invoices** (`12` valid multi-layout bills + `3` intentionally noisy/defective bills) using model **`gemini-3.5-flash`**:

### Per-Field Extraction Accuracy

| Field | Correct | Total | Accuracy |
| --- | ---: | ---: | ---: |
| `vendor_name` | 15 | 15 | 100.0% |
| `invoice_date` | 15 | 15 | 100.0% |
| `invoice_number` | 15 | 15 | 100.0% |
| `tax_id` | 15 | 15 | 100.0% |
| `subtotal` | 15 | 15 | 100.0% |
| `tax_amount` | 15 | 15 | 100.0% |
| `total_amount` | 15 | 15 | 100.0% |

### Pipeline Summary Metrics

| Metric | Value | Notes |
| --- | --- | --- |
| Model Evaluated | `gemini-3.5-flash` | Recorded in `eval_results.json` (`2026-12-07T15:59:32Z`) |
| Bills Evaluated | 15 | 12 valid synthetic bills + 3 noisy/invalid bills |
| Auto-Approval Rate | **80.0% (12/15)** | 12/12 valid bills auto-approved; 0 invalid bills approved |
| Validation Catch Rate | **100.0% (3/3)** | Caught math error (`1416.00` vs `1516.00`), bad GSTIN (`29ABCDE1234F1X5`), and future date (`2028-04-15`) |
| Average Latency / Bill | **16.940s** | Includes live Gemini Vision inference across clean & noisy bills (`9.84s`–`39.22s`) |

### Synthetic Benchmark vs. Real-World Invoices

While the pipeline achieved **100.0% field accuracy** and **100.0% validation catch rate** on `data/eval_bills/`, these numbers reflect a **controlled synthetic test set** generated with Pillow:

- **What the synthetic suite tests well:** Multi-layout generalization (corporate, boxed GST, minimalist, thermal POS, wholesale ledger), Indian GSTIN + US/EU tax IDs, negative discount line items, and controlled visual/data faults (skew, blur, scanlines, speckle noise, translucent coffee stain, math error, invalid GSTIN, future date).
- **Where real-world bills are harder:** Production invoices introduce handwritten receipts, crumpled or shadowed phone photos with perspective distortion, multi-page PDFs where line items span page breaks (currently only page 1 is rendered), complex tax exemptions/round-offs, and regional date ambiguities (`DD/MM/YYYY` vs. `MM/DD/YYYY`).

Treat these metrics as a baseline verification of end-to-end extraction, schema fidelity, and deterministic error catching—not a guarantee of zero-error OCR on arbitrary real-world documents. That gap is why confidence gating (`< 0.85`), SQLite approval triggers, and the Streamlit bounding-box review queue remain central to the workflow.
