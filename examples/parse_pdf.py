# SPDX-License-Identifier: Apache-2.0
#!/usr/bin/env python
"""
Parse a single PDF (or image / DOCX) with Tensorlake Document AI.

Usage:
    # Local dry-run, no deploy needed
    python examples/parse_pdf.py --file my.pdf --local

    # Against a deployed workflow
    tl deploy src/tensorlake_docai/workflow.py
    python examples/parse_pdf.py --file my.pdf

Output: ./debug/document.json plus one ./debug/page_N.md per page.
"""

import argparse
import base64
import shutil
from pathlib import Path

from tensorlake.applications import run_local_application, run_remote_application

from tensorlake_docai.pipeline.api import ParseRequest, ParsedDocument
from tensorlake_docai.pipeline.file_converter import normalize_file_type_and_upload
from tensorlake_docai.postprocess.draw_bboxes import visualize_document_bboxes
from tensorlake_docai.postprocess.formatter import page_to_markdown

MIME_BY_EXT = {
    ".pdf": "application/pdf",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".tif": "image/tiff",
    ".tiff": "image/tiff",
    ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    ".doc": "application/msword",
    ".xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    ".csv": "text/csv",
    ".txt": "text/plain",
}


def build_request(path: str, ocr_model: str, pages: list[int] | None) -> ParseRequest:
    if path.startswith("s3://") or path.startswith("http"):
        return ParseRequest(
            file_url=path,
            file_name=Path(path).name,
            mime_type=MIME_BY_EXT.get(Path(path).suffix.lower(), "application/pdf"),
            ocr_model=ocr_model,
            pages_to_parse=pages or None,
        )

    local = Path(path)
    if not local.exists():
        raise FileNotFoundError(path)

    return ParseRequest(
        file_bytes=base64.b64encode(local.read_bytes()).decode(),
        file_name=local.name,
        mime_type=MIME_BY_EXT.get(local.suffix.lower(), "application/pdf"),
        ocr_model=ocr_model,
        pages_to_parse=pages or None,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--file", required=True, help="Local path, s3:// URL, or https:// URL")
    parser.add_argument(
        "--ocr-model",
        default="dotsocr-cloud",
        choices=["dotsocr-cloud", "dotsocr-local", "azure-di", "textract", "gemini"],
        help="OCR backend (see docs/models.md). Default: dotsocr-cloud.",
    )
    parser.add_argument("--pages", type=int, nargs="*", help="Pages to parse (1-indexed)")
    parser.add_argument(
        "--local", action="store_true", help="Run in-process instead of remote deploy"
    )
    parser.add_argument("--out", default="debug", help="Output directory")
    parser.add_argument(
        "--draw-bboxes",
        action="store_true",
        help="Also write per-page PNGs with fragment bounding boxes overlayed",
    )
    args = parser.parse_args()

    req = build_request(args.file, args.ocr_model, args.pages)

    runner = run_local_application if args.local else run_remote_application
    handle = runner(normalize_file_type_and_upload, req.model_dump())
    print(f"Request ID: {handle.id}")

    raw = handle.output()
    if not raw or "document" not in raw:
        raise RuntimeError("No document returned")

    parsed = ParsedDocument.model_validate(raw["document"])
    print(f"Parsed {parsed.parsed_pages_count} pages with ocr_model={args.ocr_model}")

    out_dir = Path(args.out)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)

    (out_dir / "document.json").write_text(parsed.model_dump_json(indent=2))

    for page in parsed.pages or []:
        (out_dir / f"page_{page.page_number}.md").write_text(page_to_markdown(page, req))

    if args.draw_bboxes:
        is_url = args.file.startswith("s3://") or args.file.startswith("http")
        if is_url:
            print("--draw-bboxes: skipping, remote URLs are not supported (pass a local file)")
        else:
            visualize_document_bboxes(
                parsed,
                file_path=args.file,
                output_prefix=str(out_dir / "bbox_page"),
            )

    print(f"Wrote results to {out_dir}/")


if __name__ == "__main__":
    main()
