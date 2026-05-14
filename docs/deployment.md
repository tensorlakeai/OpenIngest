# Deployment

The pipeline is shipped as a [Tensorlake](https://tensorlake.ai) workflow.
`tl deploy` registers every `@function()`-decorated task and the
`@application()` entry function with the Tensorlake control plane; from then on
you can invoke the workflow remotely from any client.

## 1. Get the code

Clone (or fork) the repo — `tl deploy` needs `src/tensorlake_docai/workflow.py`,
which isn't shipped via PyPI:

```bash
git clone https://github.com/tensorlake/document-ai
cd document-ai
pip install -e .
```

## 2. Configure keys

```bash
cp .env.example .env
$EDITOR .env
set -a; source .env; set +a
```

Required at minimum: `TENSORLAKE_API_KEY`, plus the keys for whichever
`ocr_model` and VLM features you plan to enable. See
[`models.md`](models.md) for the per-backend list.

## 3. Deploy the workflow

```bash
tl deploy src/tensorlake_docai/workflow.py
```

`src/tensorlake_docai/workflow.py` imports the application entrypoint
(`normalize_file_type_and_upload` from `pipeline.file_converter`) and every
downstream task. Tensorlake walks the imported symbols to register the DAG.
The entry file must live at the package root so every registered task's
source file resolves to a path inside the deploy directory — the SDK
rejects deployments where a function is defined outside that tree.

You should see one line per `@function()` registered, ending with the
deployed application id.

## 4. Invoke it

From a Python client:

```python
from tensorlake.applications import run_remote_application
from tensorlake_docai.pipeline.file_converter import normalize_file_type_and_upload
from tensorlake_docai.pipeline.api import ParseRequest
import base64, pathlib

req = ParseRequest(
    file_name="invoice.pdf",
    mime_type="application/pdf",
    file_bytes=base64.b64encode(pathlib.Path("invoice.pdf").read_bytes()).decode(),
    ocr_model="azure-di",
)
handle = run_remote_application(normalize_file_type_and_upload, req.model_dump())
print(handle.id)
result = handle.output()
```

## Local dry-run (no deploy)

For iteration, run the entry function locally with
`run_local_application` — every task executes in-process, no Tensorlake
roundtrip:

```python
from tensorlake.applications import run_local_application
handle = run_local_application(normalize_file_type_and_upload, req.model_dump())
```

The `examples/parse_pdf.py` and `examples/extract_structured.py` scripts both
support `--local` for this mode.

## Scaling knobs

- `TENSORLAKE_MIN_CONTAINERS` — keep N warm containers per `@function`. `0`
  scales to zero (cheap, cold starts). Bump to 1–3 for low-latency prod.
- `OCR_MEMORY_IN_GB` — memory ceiling for the on-premise OCR container
  (dotsocr-cloud). Default 12.
- Per-function `max_containers` — set in code, currently capped at 200
  for the OCR tasks. Raise carefully — each container costs.

## Removing a deployment

Remove via the Tensorlake dashboard or the cloud SDK — there is no
`tl undeploy` CLI subcommand.
