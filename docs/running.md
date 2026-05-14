# Running the pipeline

Two ways to run, same `ParseRequest` payload:

| Mode | Runner | When to use |
|---|---|---|
| **Local** (`--local`) | `run_local_application` | Reading/debugging code, iterating on a request, no Tensorlake account needed |
| **Remote** | `run_remote_application` | Real workloads, large/parallel jobs, work that should survive your laptop closing |

You can prototype with `--local`, then drop the flag once you have keys and a deployed workflow.

---

## 1. Install

```bash
git clone https://github.com/tensorlake/document-ai
cd document-ai
pip install -e .
```

The `-e` (editable) flag means edits under `src/tensorlake_docai/` take effect immediately — no reinstall after each change.

Optional dev tools:

```bash
pip install -e ".[dev]"   # pytest, ruff, black
```

Sanity check:

```bash
python -c "from tensorlake_docai.pipeline.file_converter import normalize_file_type_and_upload; print('ok')"
pytest tests/ -q
```

---

## 2. Configure keys

Only the providers you actually use need keys. The `.env.example` file groups them by feature.

You can either source a `.env` file or `export` individual variables — both put the values in the environment your Python process inherits:

```bash
# Option A — .env file
cp .env.example .env
$EDITOR .env
set -a; source .env; set +a

# Option B — direct export
export GEMINI_API_KEY=...
```

`export` only lives in the current shell; new terminal = re-export.

### Keys by `ocr_model` (cheapest local stacks first)

| `ocr_model` | Required env vars |
|---|---|
| `gemini` | `GEMINI_API_KEY` |
| `azure-di` | `AZURE_DI_ENDPOINT`, `AZURE_DI_KEY` |
| `textract` | `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `AWS_REGION`, `S3_BUCKET_NAME` |
| `dotsocr-cloud` *(default)* | `MODAL_TOKEN_ID`, `MODAL_TOKEN_SECRET`, `DOCUMENT_AI_MODELS_BUCKET_NAME`, AWS creds for the bucket |
| `dotsocr-local` | Local CUDA GPU + `ONPREM_GPU_ENABLED=true` |

VLM enrichment and structured extraction additionally need one of: `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GEMINI_API_KEY`.

`TENSORLAKE_API_KEY` is **only** required for remote runs (`tl deploy` and `run_remote_application`). Pure local runs do not need it.

Missing keys silently disable the dependent feature — the rest of the pipeline keeps running.

---

## 3a. Run locally (no deploy)

```bash
export GEMINI_API_KEY=...
python examples/parse_pdf.py --file my.pdf --ocr-model gemini --local
```

What `--local` does:

- Every `@function`/`@application` in `src/tensorlake_docai/` runs **in your current Python process**, sequentially.
- External HTTP calls (Gemini, Azure, Textract, OpenAI, Anthropic, Modal) still happen for real — you just skip Tensorlake's cloud orchestrator.
- `print(...)` and `breakpoint()` work normally; you see every routing decision in your terminal.
- Single-process, single-machine — slow for large PDFs (>50 pages).
- Modal-backed OCR (`dotsocr-cloud`) still spins up a Modal container; only the orchestrator is local.

---

## 3b. Run remotely

```bash
export TENSORLAKE_API_KEY=...
# plus whatever provider keys your request will use

tl deploy src/tensorlake_docai/workflow.py
python examples/parse_pdf.py --file my.pdf --ocr-model gemini
```

Remote mode hands the request to the Tensorlake control plane, which runs each task in its own container. Routing, retries, autoscaling (e.g. `@function(max_containers=200, ...)` in `file_converter.py`) only apply here.

Re-deploy any time you change a file under `src/tensorlake_docai/`. Local mode doesn't need that — it re-imports on each invocation.

See [`deployment.md`](deployment.md) for deploy mechanics, scaling knobs, and removing a deployment.

---

## 4. Exercising more of the DAG

Both example scripts construct a `ParseRequest` — that object is the single API surface. The fields below toggle which downstream stages run; they're all defined in [`src/tensorlake_docai/pipeline/api.py`](../src/tensorlake_docai/pipeline/api.py). Edit the `ParseRequest(...)` block in `examples/parse_pdf.py` (or `examples/extract_structured.py`) and add what you need.

### Just OCR

```python
ParseRequest(
    file_bytes=..., file_name="my.pdf", mime_type="application/pdf",
    ocr_model="gemini",
)
```

### OCR + VLM enrichment

```python
ParseRequest(
    file_bytes=..., file_name="my.pdf", mime_type="application/pdf",
    ocr_model="gemini",
    table_summarization=True,    # describe each table with a VLM
    figure_summarization=True,   # describe each figure with a VLM
    chart_extraction=True,       # extract data series from charts
    detect_signature=True,       # Textract-based; needs AWS keys
)
```

### OCR + structured extraction

Use `examples/extract_structured.py`:

```bash
python examples/extract_structured.py \
    --file invoice.pdf \
    --schema Invoice \
    --ocr-model gemini \
    --model-provider gemini \
    --chunk-strategy page \
    --enable-citation \
    --local
```

The bundled `Invoice` and `Customer` Pydantic schemas live at the top of that file — drop your own `BaseModel` in and add it to `SCHEMA_REGISTRY`.

`--skip-ocr` routes straight from `FILE_CONVERTOR → VLMExtractionTask`, skipping OCR entirely. Useful for screenshots and forms with poor OCR signal.

### Page classification

```python
from tensorlake_docai.pipeline.api import (
    ClassificationRequest, PageClassDefinition,
)

ParseRequest(
    ..., ocr_model="gemini",
    page_classification_request=ClassificationRequest(
        class_definitions=[
            PageClassDefinition(class_name="invoice", description="Has invoice header + line items"),
            PageClassDefinition(class_name="contract", description="Legal terms, signature block"),
        ],
        classification_type="multi_class",
    ),
)
```

### Page selection, chunking, table format

```python
ParseRequest(
    ..., ocr_model="gemini",
    pages_to_parse=[1, 2, 5],         # 1-indexed
    chunk_strategy="page",            # "none" | "page" | "section" | "fragment"
    table_output_mode="html",         # "markdown" | "html" | "json"
    table_merging=True,               # stitch tables that span pages
)
```

### Form filling

```python
from tensorlake_docai.pipeline.api import FormFillingRequest

ParseRequest(
    ..., form_filling=FormFillingRequest(fill_prompt="Fill applicant fields from the source PDF"),
)
```

Routes through the `FormFilling` task instead of the OCR branch. See `extraction/form_filling.py`.

---

## What you get back

Both examples produce a `ParsedDocument` (`pipeline/api.py`):

| Field | Contents |
|---|---|
| `pages[]` | Every page with `page_fragments[]` (text/table/figure/chart/signature/...), bounding boxes, `ref_id`s |
| `chunks[]` | Flattened content per `chunk_strategy` |
| `structured_data` | Schema-extracted JSON |
| `page_classes[]` | Classification results |
| `merged_tables[]` | Cross-page table stitching |
| `usage` | Token counts per stage (OCR / VLM / extraction / header correction) |

`parse_pdf.py` writes `./debug/document.json` plus one markdown file per chunk. `extract_structured.py` prints `structured_data` to stdout.

---

## Tests as runnable docs

```bash
pytest tests/ -q                          # full suite
pytest tests/test_pipeline_routing.py -v  # one passing test per DAG branch
pytest tests/test_routing.py -v
```

`tests/test_pipeline_routing.py` is the most useful file to skim once — every routing predicate has a test that shows the exact `ParseRequest` fields that send a request down each branch.
