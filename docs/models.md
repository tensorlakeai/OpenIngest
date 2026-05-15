# OCR models

Tensorlake Document AI ships four OCR backends. Pick the one that matches your
constraints (cost, latency, features, deployment model) and pass it via
`ocr_model` on the `ParseRequest`.

## Backend comparison

| `ocr_model` | Provider | Native PDF | Cell bboxes | Forms / KV | Barcodes | Custom prompt | Hardware |
|-------------|----------|:---:|:---:|:---:|:---:|:---:|----------|
| `dotsocr-local` | DotsOCR | converts | ✅ | ✅ | ✅ | ✅ | Tensorlake GPU worker (CUDA) |
| `azure-di` *(default)* | Azure Document Intelligence | ✅ | ✅ | ✅ | — | — | Azure cloud |
| `textract` | AWS Textract | ✅ | ✅ | ✅ | — | — | AWS cloud |
| `gemini` | Google Gemini VLM | ✅ | ✅ | partial | — | ✅ | Google cloud |

`dotsocr-local` is only deployable when a GPU worker is available — i.e. an
on-prem Tensorlake deployment with `LOCAL_GPU_ENABLED=true` and
`GPU_MODELS` configured on the worker, or a local `--local` run on a
CUDA-equipped host. Requests that ask for `dotsocr-local` without a GPU are
rejected upfront with a `RequestError` suggesting one of the cloud backends.

## Picking a model

- **Don't know yet?** Start with `azure-di` — fast cloud OCR with cell-level
  table bboxes, no GPU required.
- **Need signatures or async S3 jobs?** `textract`.
- **VLM-style semantic OCR?** `gemini` — slower but reads context.
- **Running on hardware you control?** `dotsocr-local` keeps inference on
  your own GPU and ships the serving optimizations in this repo (vLLM,
  two-stage Ovis figure OCR, masked-region retries).

## Required env vars

See [`.env.example`](../.env.example) — each backend lists its keys with the
features it unlocks. Missing keys disable that backend; the rest of the
pipeline still runs.

## Figure OCR (optional, dotsocr-local only)

When `LOCAL_GPU_ENABLED=true`, DotsOCR outputs are post-processed by
[Ovis2.5-9B](https://huggingface.co/AIDC-AI/Ovis2.5-9B) running on the same
GPU pool. The Ovis pass classifies each cropped figure (`BARCODE`, `CHART`,
`DIAGRAM`, `FORM`, `TABLE`, `OTHER`) and extracts content with a
type-specific prompt. Falls back to plain DotsOCR output when disabled.
