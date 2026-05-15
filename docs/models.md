# OCR models

Tensorlake Document AI ships five OCR backends. Pick the one that matches your
constraints (cost, latency, features, deployment model) and pass it via
`ocr_model` on the `ParseRequest`.

## Backend comparison

| `ocr_model` | Provider | Native PDF | Cell bboxes | Forms / KV | Barcodes | Custom prompt | Hardware |
|-------------|----------|:---:|:---:|:---:|:---:|:---:|----------|
| `dotsocr-cloud` *(default)* | DotsOCR | converts | ✅ | ✅ | ✅ | ✅ | Modal GPU (cloud) |
| `dotsocr-local` | DotsOCR | converts | ✅ | ✅ | ✅ | ✅ | Your CUDA host (on-prem / `--local`) |
| `azure-di` | Azure Document Intelligence | ✅ | ✅ | ✅ | — | — | Azure cloud |
| `textract` | AWS Textract | ✅ | ✅ | ✅ | — | — | AWS cloud |
| `gemini` | Google Gemini VLM | ✅ | ✅ | partial | — | ✅ | Google cloud |

`dotsocr-local` is only deployable when a GPU worker is available — i.e. an
on-prem Tensorlake deployment with `ONPREM_GPU_ENABLED=true` and
`GPU_MODELS` configured on the worker, or a local `--local` run on a
CUDA-equipped host. On Tensorlake Cloud (which doesn't currently
provision GPU workers for application functions), use `dotsocr-cloud`.
Requests that ask for `dotsocr-local` on a cloud deployment are rejected
upfront with a `RequestError` pointing at `dotsocr-cloud`.

## Picking a model

- **Don't know yet?** Start with `dotsocr-cloud` (Dots.mocr on Modal) — fast,
  accurate, and the default. Good for invoices, tables and most business
  documents.
- **Need signatures or async S3 jobs?** `textract`.
- **VLM-style semantic OCR?** `gemini` — slower but reads context.
- **Custom prompts or barcodes on Tensorlake Cloud?** `dotsocr-cloud` (Modal GPU).
- **Running on-prem with your own GPUs?** `dotsocr-local` keeps inference
  on hardware you control — no Modal hop.

## Required env vars

See [`.env.example`](../.env.example) — each backend lists its keys with the
features it unlocks. Missing keys disable that backend; the rest of the
pipeline still runs.

## Figure OCR (optional, dotsocr-cloud / dotsocr-local only)

When `ONPREM_GPU_ENABLED=true`, DotsOCR outputs are post-processed by
[Ovis2.5-9B](https://huggingface.co/AIDC-AI/Ovis2.5-9B) running on a
local GPU. The Ovis pass classifies each cropped figure (`BARCODE`,
`CHART`, `DIAGRAM`, `FORM`, `TABLE`, `OTHER`) and extracts content with a
type-specific prompt. Falls back to plain DotsOCR output when disabled.
