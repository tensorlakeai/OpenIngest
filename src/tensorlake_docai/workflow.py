# SPDX-License-Identifier: Apache-2.0
"""
`tl deploy` entrypoint for the Tensorlake Document AI pipeline.

This file is the deploy target. It must live at the root of the
`tensorlake_docai` package so that every `@function()`/`@application()`
task it imports resolves to a source file under the same directory
tree — the Tensorlake SDK rejects deployments where a registered
function is defined outside the deploy file's directory.

Usage:
    pip install -e .
    tl deploy src/tensorlake_docai/workflow.py

Invoke with `run_remote_application(normalize_file_type_and_upload, ...)`
from a Python client — see `examples/parse_pdf.py`.
"""

# Application entry — file conversion + OCR routing.
from tensorlake_docai.pipeline.file_converter import normalize_file_type_and_upload  # noqa: F401

# Downstream OCR tasks.
from tensorlake_docai.ocr.azure import FullPageAzureTask  # noqa: F401
from tensorlake_docai.ocr.textract import FullPageTextractTask  # noqa: F401
from tensorlake_docai.ocr.gemini import FullPageGeminiTask  # noqa: F401
from tensorlake_docai.ocr.dots_ocr_cloud_gpu import DotsOCRCloudGPUTask  # noqa: F401

# On-prem-only (gated by `routing.validate_ocr_model_availability`):
from tensorlake_docai.ocr.dots_ocr_local_gpu import DotsOCRLocalGPUTask  # noqa: F401
from tensorlake_docai.ocr.figure_ocr import OvisFigureOCRTask  # noqa: F401

# Post-OCR enrichment.
from tensorlake_docai.tables.table_merging import TableMerging  # noqa: F401
from tensorlake_docai.vlm.cloud import VLMExtractionTask  # noqa: F401
from tensorlake_docai.vlm.ovis_summarization import OvisSummarizationTask  # noqa: F401
from tensorlake_docai.extraction.form_filling import FormFilling  # noqa: F401

# Output formatting (terminal node).
from tensorlake_docai.pipeline.output_formatter import format_final_output  # noqa: F401
