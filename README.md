# Open Ingest

Open Ingest is a distributed ingestion API that turns unstructured data into LLM-ready outputs: layout-aware markdown, structured data from charts and figures.

It runs on Tensorlake's serverless orchestration engine: Python functions executed inside Firecracker microVMs, with S3 as the durable substrate for RPC, queues, and checkpoints. There's no separate queues or orchestration engine to wire up — the runtime treats S3 as the system of record, so every stage of an ingestion pipeline is durable and resumable by default. 

This codebase has been in production for over a year, processing documents for Tensorlake's customers across finance, healthcare, and legal workloads. We're open-sourcing it so developers can build their own ingestion pipelines on the same runtime — fork the repo, write Python functions for whatever extraction, enrichment, or routing logic your project needs, and Tensorlake orchestrate handles scheduling, scaling, and durability. 

Open Ingest is also the reference implementation for ingestion projects using Tensorlake's Orchestration engine: if you want to see how durable execution, microVM sandboxing, and S3-backed coordination compose into a real production system, the code is here.

---

## What it does

Given a PDF, image, DOCX, or Office file, the workflow:

1. **Normalizes** the file. MIME type is detected from content (via `python-magic`) with filename and `Content-Type` as fallbacks, then each format is routed through a dedicated path:

   | Input | What happens | Tool | Downstream MIME |
   |-------|--------------|------|-----------------|
   | PDF | Passed through; page count via `pypdf` | — | `application/pdf` |
   | JPG / PNG / single-page TIFF | Passed through as 1 page | — | `image/*` |
   | Multi-page TIFF | Frame count via `PIL.Image.n_frames` | Pillow | `image/tiff` |
   | DOCX | Parsed in-process to structured pages + bboxes; a preview PDF is rendered and returned as base64 | `docx_parsing` | `text/html` |
   | DOC | Converted to DOCX, then routed to the DOCX path | LibreOffice (`soffice`) | `text/html` |
   | XLSX / XLS / XLSM | Each sheet → HTML table → split on empty rows → Markdown; sheet name kept as `page_class` | `pandas` + `markdownify` | `text/table` |
   | TXT / HTML / CSV / XML / MD | Decoded as UTF-8, with `chardet` fallback for other encodings (CSV preserved for structured extraction) | `chardet` | `text/plain` or `text/csv` |
   | P7M (PKCS#7) | Inner payload extracted, MIME re-detected, then routed by the new type | `openssl cms` / `smime` / `pkcs7` | depends on inner content |
   | Anything else LibreOffice can open (RTF, ODT, PPT, …) | Converted to PDF | LibreOffice (`soffice`) | `application/pdf` |

   Quota and `pages_to_parse` validation runs after normalization, so out-of-range pages fail before any OCR or VLM cost is incurred.
2. **Runs OCR** with the provider of your choice — five backends ship:

   | `ocr_model` | Provider | Best for |
   |-------------|----------|----------|
   | `dotsocr-cloud` *(default)* | [DotsOCR](https://github.com/rednote-hilab/dots.mocr) on [Modal](https://modal.com) cloud GPU | Complex documents, fast process, our default |
   | `dotsocr-local` | [DotsOCR](https://github.com/rednote-hilab/dots.mocr) on local GPU (Tensorlake) | Same model, your hardware |
   | `azure-di` | [Azure Document Intelligence](https://azure.microsoft.com/en-us/products/ai-services/ai-document-intelligence) | Fast cloud OCR with cell-level table bboxes |
   | `textract` | [AWS Textract](https://aws.amazon.com/textract/) | Native PDF, signatures, async S3 jobs |
   | `gemini` | [Google Gemini](https://ai.google.dev/) VLM | VLM-powered semantic OCR |

3. **Enriches** with VLM passes (optional): table summarization, figure
   summarization, table merging for cross-page tables, chart extraction, page classification, signature detection.
4. **Extracts structured data** against a JSON schema with citation tracking.
5. **Returns** a single `ParsedDocument` (pages, fragments, tables, structured
   outputs, usage) — no DB, no webhooks.

See [`docs/pipeline.md`](docs/pipeline.md) for the full DAG and
[`docs/models.md`](docs/models.md) for the OCR backend comparison.

---

## Features

Each stage is independent — toggle only what you need. Every feature below is gated by one field on `ParseRequest` and exposed as a CLI flag on `examples/parse_pdf.py`. Run `python examples/parse_pdf.py --help` for the full list, or [`docs/running.md`](docs/running.md) §4 for the field-by-field map.

### Layout & OCR (always on)

Layout-aware text, tables, figures, charts, formulas, headers, footers, page numbers, and reading order — across five interchangeable OCR backends ([`docs/models.md`](docs/models.md)). Output is a `ParsedDocument` with per-fragment bounding boxes and `ref_id`s, so anything downstream can re-locate the source pixels.

### Table enrichment

| Feature | CLI flag | What it does |
|---|---|---|
| **Cross-page table merging** | `--table-merging` | Stitches tables that wrap across pages, and same-page tables split by intervening text. Uses a fast Gemini "is this a continuation?" prompt per pair and falls back to a visual-alignment pass when column counts disagree. |
| **Table summarization** | `--table-summarization` | One-sentence VLM summary attached to each table; `--table-summarization-prompt` overrides the default. |
| **Table cell grounding** | `--table-cell-grounding` | Per-cell bounding boxes — useful for click-to-source UIs. |
| **Table output format** | `--table-output-mode {markdown,html,json}` | Markdown by default; HTML preserves merged cells and spans. |

### Figure & chart enrichment

| Feature | CLI flag | What it does |
|---|---|---|
| **Figure summarization** | `--figure-summarization` | VLM caption per figure; `--figure-summarization-prompt` overrides. |
| **Figure grounding** | `--figure-grounding` | Bounding boxes for text regions inside figures. |
| **Chart extraction** | `--chart-extraction` | Extracts the underlying data series as JSON — line, bar, pie, scatter. |
| **Figure OCR prompt** | `--figure-ocr-prompt` | Override the on-premise DotsOCR figure-OCR prompt. |

### Forms

| Feature | CLI flag | What it does |
|---|---|---|
| **Key-value extraction** | `--key-value-extraction` | Pulls key/value pairs out of form-shaped regions without a schema. |
| **Structured extraction** | (use `extract_structured.py`) | Schema-driven extraction with citations — JSON Schema or Pydantic. See [`docs/running.md`](docs/running.md). |
| **Form filling** | `form_filling=FormFillingRequest(...)` | Fills the source PDF/DOCX with extracted values and returns a base64 of the filled doc. Python-only — see [`docs/running.md`](docs/running.md). |

### Detection

| Feature | CLI flag | What it does |
|---|---|---|
| **Signature detection** | `--detect-signature` | Locates signatures via Textract; needs AWS keys. |
| **Strikethrough removal** | `--detect-strikethrough` | Erases struck-through text *before* OCR so it doesn't pollute the output. Needs the `strikethrough_detector` Modal app — see [`docs/running.md`](docs/running.md) §2b. |
| **Barcode detection** | `--detect-barcode` | Decodes 1D/2D barcodes (QR, Code-128, etc.). |

### Page-level routing

| Feature | CLI flag | What it does |
|---|---|---|
| **Page classification** | `--classify NAME:DESCRIPTION` (repeatable) | Multi-label or `--classification-type multi_class` classification using natural-language class definitions. |
| **Cross-page header detection** | `--xpage-header-detection` | Drops repeating page headers/footers from the output. |
| **Page selection** | `--pages 1 2 5` | 1-indexed; saves both money and time on long docs. |
| **Chunking** | `--chunk-strategy {none,page,section,fragment}` | Controls the granularity of `chunks[]` in the output. |
| **Drop fragment types** | `--ignore-sections page_footer figure` | Filter unwanted fragments from the final document. |

---

## Quickstart

Two ways to run — same `ParseRequest` payload, different runner:

- **Local** (`--local`) — no deploy, no Tensorlake account. Every task runs in your Python process. Best for reading, debugging, and iterating on a request.
- **Remote** — `tl deploy` once, then each task runs in its own container with autoscaling and retries.

### Local run (no deploy)

```bash
git clone https://github.com/tensorlake/document-ai
cd document-ai
pip install -e .

export GEMINI_API_KEY=...      # cheapest OCR path — needs only this one key
python examples/parse_pdf.py --file my.pdf --ocr-model gemini --local
```

Results are written to debug/

Add `--draw-bboxes` to also write `debug/bbox_page_N.png` per page, with fragment bounding boxes overlayed on the rendered page image — handy for sanity-checking layout output. Local files only.

`TENSORLAKE_API_KEY` is **not** required for local runs.

`--local` only changes where the workflow itself runs — it doesn't bypass external OCR backends. If you pick `dotsocr-cloud` or `dotsocr-local`, you still need a one-time `modal deploy` of `src/tensorlake_docai/modal_runtimes/dots_ocr_cloud_gpu.py` plus `MODAL_TOKEN_ID` / `MODAL_TOKEN_SECRET`. Other backends (`azure-di`, `textract`, `gemini`) need their own provider keys.

### Remote run

```bash
cp .env.example .env
$EDITOR .env                   # add TENSORLAKE_API_KEY + provider keys you'll use
set -a; source .env; set +a

# One-time: deploy the Modal GPU apps you'll use.
# See docs/running.md §2b for details.
pip install modal
modal deploy src/tensorlake_docai/modal_runtimes/dots_ocr_cloud_gpu.py   # dotsocr-cloud / dotsocr-local
modal deploy src/tensorlake_docai/ocr/adaptive_threshold_stage.py        # only if you use detect_strikethrough=True

tl deploy src/tensorlake_docai/workflow.py
python examples/parse_pdf.py --file my.pdf --ocr-model dotsocr-cloud
```

`tl deploy` and `modal deploy` are independent deploys — the Tensorlake bundle in `src/tensorlake_docai/workflow.py` orchestrates the pipeline, while the Modal apps host GPU-bound stages (DotsOCR, strikethrough detection). Re-deploy each only when its own files change.

For structured extraction (works in both modes):

```bash
python examples/extract_structured.py --file invoice.pdf --schema Invoice --local
```

See [`docs/running.md`](docs/running.md) for the full walkthrough — per-backend key
matrix, VLM/structured-extraction/page-classification examples, and the
`ParseRequest` knobs that toggle each DAG stage.

---

## Bring-your-own-keys

The pipeline is provider-agnostic — supply only the keys for the backends you
plan to use. The `.env.example` file groups them by feature:

- **[Tensorlake](https://tensorlake.ai)** (required if you want a deployed application): `TENSORLAKE_API_KEY`
- **[DotsOCR](https://github.com/rednote-hilab/dots.mocr) on [Modal](https://modal.com)** (`dotsocr-cloud`): `MODAL_TOKEN_ID`, `MODAL_TOKEN_SECRET` — plus a one-time `modal deploy` of `src/tensorlake_docai/modal_runtimes/dots_ocr_cloud_gpu.py` (see [`docs/running.md`](docs/running.md) §2b). Model weights are baked into the Modal image at deploy time (~25 GB from Hugging Face Hub on the first deploy; cached image layer on subsequent deploys).
- **[Azure Document Intelligence](https://azure.microsoft.com/en-us/products/ai-services/ai-document-intelligence)** (`azure-di`): `AZURE_DOCUMENT_INTELLIGENCE_ENDPOINT`, `AZURE_DOCUMENT_INTELLIGENCE_KEY`
- **[AWS Textract](https://aws.amazon.com/textract/)** (`textract`): `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `AWS_REGION`, `S3_BUCKET_NAME`
- **[Google Gemini](https://ai.google.dev/) VLM** (`gemini`): `GEMINI_API_KEY`
- **VLM enrichment / structured extraction**: any of `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GEMINI_API_KEY`

Missing keys silently disable the dependent feature — the rest of the pipeline
keeps running.

---

## Project layout

```
document-ai/
├── examples/                    # parse_pdf.py, extract_structured.py
├── src/tensorlake_docai/
│   ├── workflow.py              # `tl deploy` entrypoint (imports all tasks)
│   ├── pipeline/                # file_converter, routing, output_formatter, api
│   ├── ocr/                     # azure, textract, gemini, dots_ocr_*, figure_ocr
│   ├── vlm/                     # cloud + on-premise summarization
│   ├── extraction/              # structured extraction + chunking + schemas
│   ├── tables/                  # cross-page merging, cell grounding, correction
│   ├── preprocess/              # pre-OCR page-image cleanup (strikethrough removal)
│   ├── postprocess/             # header correction, formatter, output cleaner
│   ├── models/                  # ParseResult, PageLayout, etc.
│   ├── providers/               # LLM client wrappers
│   ├── prompts/                 # prompt templates
│   └── modal_runtimes/          # Modal container definitions for on-prem OCR
├── docs/                        # pipeline.md, models.md, running.md, deployment.md
├── pyproject.toml
└── .env.example
```

---

## Status & support

- **License**: Apache-2.0
- **Maintenance**: bug fixes and security patches, light feature work
- **Issues**: [github.com/tensorlake/document-ai/issues](https://github.com/tensorlake/document-ai/issues)
- **Security**: report to support@tensorlake.ai (see [`SECURITY.md`](SECURITY.md))
- **Contributing**: see [`CONTRIBUTING.md`](CONTRIBUTING.md)

---

## Acknowledgments

This pipeline stands on the shoulders of several open-source models and
libraries. Credit and thanks to:

- **[DotsOCR](https://github.com/rednote-hilab/dots.mocr)** (rednote-hilab) —
  the layout + OCR model behind `dotsocr-cloud` and `dotsocr-local`. A small
  amount of preprocessing and output-cleaning code is adapted from the
  upstream repo (see SPDX headers in `src/tensorlake_docai/ocr/` and
  `src/tensorlake_docai/postprocess/output_cleaner.py`).
- **[Ovis2.5-9B](https://huggingface.co/AIDC-AI/Ovis2.5-9B)** (AIDC-AI) —
  the VLM used for figure OCR classification and extraction when
  `LOCAL_GPU_ENABLED=true`.
- **[vLLM](https://github.com/vllm-project/vllm)** — the inference server
  used inside the GPU OCR container.
- **[jdeskew](https://github.com/phamquiluan/jdeskew)** — skew-correction
  used during page preprocessing.

The commercial OCR/VLM providers above (Azure, AWS, Google, Modal) are
accessed via their public APIs using your own keys; no provider code is
redistributed in this repo.
