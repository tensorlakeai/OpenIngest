# OCR models

Tensorlake Document AI ships five OCR backends. Pick the one that matches your
constraints (cost, latency, features, deployment model) and pass it via
`ocr_model` on the `ParseRequest`.

## Backend comparison

| `ocr_model` | Provider | Native PDF | Cell bboxes | Forms / KV | Barcodes | Custom prompt | Hardware |
|-------------|----------|:---:|:---:|:---:|:---:|:---:|----------|
| `dotsocr-cloud` *(default)* | DotsOCR | converts | ✅ | ✅ | ✅ | ✅ | Modal GPU (cloud) |
| `dotsocr-local` | DotsOCR | converts | ✅ | ✅ | ✅ | ✅ | Tensorlake GPU (yours) |
| `azure-di` | Azure Document Intelligence | ✅ | ✅ | ✅ | — | — | Azure cloud |
| `textract` | AWS Textract | ✅ | ✅ | ✅ | — | — | AWS cloud |
| `gemini` | Google Gemini VLM | ✅ | ✅ | partial | — | ✅ | Google cloud |

## Picking a model

- **Don't know yet?** Start with `dotsocr-cloud` (Dots.ocr on Modal) — fast,
  accurate, and the default. Good for invoices, tables and most business
  documents.
- **Need signatures or async S3 jobs?** `textract`.
- **VLM-style semantic OCR?** `gemini` — slower but reads context.
- **Custom prompts, barcodes, or you want to host the model?**
  `dotsocr-cloud` (Modal GPU) or `dotsocr-local` (your GPU pool).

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
