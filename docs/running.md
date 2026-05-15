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
| `azure-di` | `AZURE_DOCUMENT_INTELLIGENCE_ENDPOINT`, `AZURE_DOCUMENT_INTELLIGENCE_KEY` |
| `textract` | `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `AWS_REGION`, `S3_BUCKET_NAME` |
| `dotsocr-cloud` *(default)* | `MODAL_TOKEN_ID`, `MODAL_TOKEN_SECRET` |
| `dotsocr-local` | Local CUDA GPU + `LOCAL_GPU_ENABLED=true` |

VLM enrichment and structured extraction additionally need one of: `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GEMINI_API_KEY`.

`TENSORLAKE_API_KEY` is **only** required for remote runs (`tl deploy` and `run_remote_application`). Pure local runs do not need it.

Missing keys silently disable the dependent feature — the rest of the pipeline keeps running.

---

## 2b. Deploy the Modal GPU apps

Two GPU-bound stages run on Modal, each deployed as its own Modal app — independent of `tl deploy` and of each other:

| Modal app file | Default Modal app name | Override env var | Needed when |
|---|---|---|---|
| [`src/tensorlake_docai/modal_runtimes/dots_ocr_cloud_gpu.py`](../src/tensorlake_docai/modal_runtimes/dots_ocr_cloud_gpu.py) | `dots_ocr_app` | `DOTS_OCR_APP_NAME` | `ocr_model` is `dotsocr-cloud` (default) or `dotsocr-local` |
| [`src/tensorlake_docai/ocr/adaptive_threshold_stage.py`](../src/tensorlake_docai/ocr/adaptive_threshold_stage.py) | `strikethrough_detector` | `STRIKETHROUGH_APP_NAME` | `ParseRequest(detect_strikethrough=True, ...)` |

If you set either override, it must be exported in **both** the environment where you run `modal deploy` *and* the environment where the workflow runs, since each side reads the variable independently when registering and resolving the Modal app.

Skip the DotsOCR app entirely if you only plan to use `gemini`, `azure-di`, or `textract`. Skip the strikethrough app if you never set `detect_strikethrough=True`.

```bash
pip install modal
modal token new                                       # one-time auth (or rely on MODAL_TOKEN_ID/SECRET in .env)
```

### DotsOCR app (default name `dots_ocr_app`)

```bash
modal deploy src/tensorlake_docai/modal_runtimes/dots_ocr_cloud_gpu.py
```

The Modal app registers under the name `dots_ocr_app` (`src/tensorlake_docai/ocr/utils.py`). Override with `DOTS_OCR_APP_NAME` if you need a different name. Re-run `modal deploy` only when the source file changes.

**Model weights.** Both [rednote-hilab/dots.mocr](https://huggingface.co/rednote-hilab/dots.mocr) (layout/OCR) and [AIDC-AI/Ovis2.5-9B](https://huggingface.co/AIDC-AI/Ovis2.5-9B) (figure OCR) are baked into the Modal image at `modal deploy` time via `image.run_function(_bake_model_weights)`. The first `modal deploy` is slow (downloads ~25 GB from HF Hub once); subsequent re-deploys reuse the cached image layer. No external buckets, S3 credentials, or pre-seeded Modal Volumes required. Re-bake by re-running `modal deploy` whenever you want a fresher revision from HF.

**Cold starts.** Both `DotsOCRInference` and `OvisInference` ship with `min_containers=0`, so containers scale fully to zero when idle. The first request after an idle period pays ~60–90s while a fresh H100 container boots and vLLM loads weights from disk into GPU VRAM; subsequent requests within `scaledown_window=120s` reuse the warm container. If you want to avoid the cold-start hit (at the cost of one H100 sitting warm 24/7), bump `min_containers=1` on the relevant `@app.cls(...)` decorator in `src/tensorlake_docai/modal_runtimes/dots_ocr_cloud_gpu.py` and re-deploy.

### Strikethrough detector app (default name `strikethrough_detector`)

Needed only when callers set `detect_strikethrough=True` on `ParseRequest`. The GPU container runs a small object-detection model that erases strikethrough lines before OCR.

```bash
modal deploy src/tensorlake_docai/ocr/adaptive_threshold_stage.py
```

**No volume seeding required.** The detector weights ([`tensorlake/strikethrough-detector`](https://huggingface.co/tensorlake/strikethrough-detector)) are pulled from Hugging Face Hub and baked into the Modal image at build time, so the first deploy is slow but cold starts after that are fast. Re-deploy only when `adaptive_threshold_stage.py` changes (or when you want a newer revision of the HF model).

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
- Modal-backed OCR (`dotsocr-cloud`) still spins up a Modal container; only the orchestrator is local. The Modal app must already be deployed — see [section 2b](#2b-deploy-the-modal-gpu-app-only-for-dotsocr-cloud--dotsocr-local).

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
