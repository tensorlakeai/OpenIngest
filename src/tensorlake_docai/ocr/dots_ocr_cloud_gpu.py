# SPDX-License-Identifier: Apache-2.0
import os
from io import BytesIO
from itertools import batched

from tensorlake_docai.postprocess.header_correction import correct_document_headers
from tensorlake_docai.models.intermediate_objects import ParseResult
from tensorlake_docai.ocr.utils import DEPLOYMENT_APP_NAME, BatchProcessor
from tensorlake_docai.pipeline.output_formatter import format_final_output
from tensorlake_docai.pipeline.simple_page_creator import ImageDimensions, consecutive_numbers
from tensorlake_docai.extraction.structured_extraction_functions import StructuredExtraction
from tensorlake_docai.tables.table_merging import TableMerging
from tensorlake.applications import RequestContext, Retries, cls, function
from tensorlake.applications import RequestError as RequestException
from tensorlake_docai.vlm.cloud import VLMExtractionTask
from tensorlake_docai.vlm.workflow_images import ocr_modal_lightweight_image
from tensorlake_docai.pipeline.routing import (
    FILE_TYPE_MAPPING,
    on_prem_ocr_should_go_to_output_formatter,
    on_premise_ocr_should_go_to_structured_extraction,
    on_premise_ocr_should_go_to_vlm_extraction,
    should_route_to_table_merging,
)

SECRETS = [
    "AWS_ACCESS_KEY_ID",
    "AWS_SECRET_ACCESS_KEY",
    "AWS_REGION",
    "OCR_MODEL_NAME",
    "DOCUMENT_AI_MODELS_BUCKET_NAME",
    "MODAL_TOKEN_ID",
    "MODAL_TOKEN_SECRET",
    "USE_AZURE_OPENAI",
    "AZURE_OPENAI_ENDPOINT",
    "AZURE_OPENAI_API_KEY",
    "AZURE_OPENAI_MODEL_DEPLOYMENT_NAME",
]

MEMORY_IN_GB = int(os.getenv("OCR_MEMORY_IN_GB", "12"))


@cls()
class DotsOCRCloudGPUTask(BatchProcessor):
    def __init__(self):
        # Don't pass batch_size=None explicitly - let BatchProcessor use default
        super().__init__(memory_gb=MEMORY_IN_GB / 8)

    def get_processing_batches(
        self,
        parse_result: ParseResult,
        image_dimensions: ImageDimensions = ImageDimensions(),
    ):
        req = parse_result.request
        file_type = FILE_TYPE_MAPPING[req.mime_type]
        file_bytes = req.file_bytes

        # Total pages already computed by file_convertor.count_document_pages and
        # stored on the document layout — reuse it rather than re-opening the file.
        total = parse_result.document_layout.total_pages

        if file_type != "pdf":
            if file_type in ("tif", "tiff"):
                # Multi-page TIFF: reuse total_pages from document_layout when available
                # (set by file_convertor.count_document_pages); only re-open the file
                # in the test path where document_layout is not pre-populated.
                if not total:
                    import io

                    from PIL import Image

                    with Image.open(io.BytesIO(file_bytes)) as img:
                        total = getattr(img, "n_frames", 1)

                wanted = sorted(set(req.pages_to_parse or list(range(1, total + 1))))
            else:
                # For single-image formats (jpg, png), only page 1
                wanted = [1]

            yield BatchProcessor.ProcessingBatch(
                page_numbers=wanted,
                payload_kind="images",
                payload=None,
                original_sizes={},  # Not applicable for direct image/tiff/pdf bytes
            )
            return

        # PDF path: reuse total_pages from document_layout when available
        # (set by file_convertor.count_document_pages); only re-open the file
        # in the test path where document_layout is not pre-populated.
        if not total:
            from pypdf import PdfReader

            total = len(PdfReader(BytesIO(file_bytes)).pages)
        wanted = sorted(set(req.pages_to_parse or list(range(1, total + 1))))

        # Choose chunk size to balance concurrency
        chunk_size = 25
        for run in consecutive_numbers(wanted):
            for chunk in batched(run, chunk_size):
                pages = list(chunk)
                yield BatchProcessor.ProcessingBatch(
                    page_numbers=pages,
                    payload_kind="pdf",
                    payload=None,  # Unused by process_batch
                    original_sizes={},  # Not applicable for direct PDF bytes
                )

    async def _try_modal_inference_from_bytes(
        self,
        file_bytes: bytes,
        file_type: str,
        page_numbers: list[int],
        sampling_params_dict: dict | None = None,
        figure_ocr_prompt: str | None = None,
        include_image_in_output: bool = False,
        detect_barcode: bool = False,
        key_value_extraction: bool = False,
        request_id: str | None = None,
    ):
        """
        Use Modal to process generic bytes (image/TIFF/PDF) with SimplePageCreator inside the container.
        """
        try:
            import time

            import modal

            if sampling_params_dict is None:
                sampling_params_dict = {
                    "temperature": 0.1,
                    "top_p": 1.0,  # ← MUST be 1.0 (matches original dots.ocr default)
                    "max_tokens": 16384,
                    # 'repetition_penalty': 1.05,  # Prevent endless repetition
                }
            t0 = time.time()
            with modal.enable_output():
                inference_cls = modal.Cls.from_name(
                    DEPLOYMENT_APP_NAME, "DotsOCRInference", environment_name="dev"
                )
                (
                    outputs,
                    timing_info,
                ) = await inference_cls().run_vllm_dots_inference_from_bytes.remote.aio(
                    file_bytes,
                    file_type,
                    page_numbers or [],
                    sampling_params_dict,
                    figure_ocr_prompt,
                    debug_save_figures=False,  # Set to True to save cropped figures for debugging
                    include_image_in_output=include_image_in_output,
                    detect_barcode=detect_barcode,
                    key_value_extraction=key_value_extraction,
                    request_id=request_id,
                )

            dt = time.time() - t0
            print(f"Total modal inference time: {dt:.2f}s (pages: {len(outputs)})")
            if timing_info:
                ovis = timing_info.get("ovis_detailed", {})
                print("Timing breakdown:")
                print(f"  0. Image creation:      {timing_info.get('image_creation', 0):.2f}s")
                print(f"  1. DotsOCR page OCR:    {timing_info.get('dots_ocr_inference', 0):.2f}s")
                for ps in timing_info.get("per_page_stats", []):
                    print(
                        f"     Page {ps['page']}: image={ps.get('image_size', '?')}, "
                        f"prompt_tok={ps.get('prompt_tokens', 0)}, out_tok={ps.get('output_tokens', 0)}, "
                        f"ttft={ps.get('ttft_s', 0):.2f}s, total={ps.get('total_s', 0):.2f}s, "
                        f"{ps.get('tok_per_s', 0):.0f} tok/s"
                    )
                print(
                    f"     System throughput:   {timing_info.get('system_tok_per_s', 0):.0f} tok/s "
                    f"({timing_info.get('total_output_tokens', 0)} total output tokens across {len(timing_info.get('per_page_stats', []))} pages)"
                )
                print(f"  2. Ovis classification: {ovis.get('classification', 0):.2f}s")
                print(
                    f"  3. Figure extraction:   Ovis {ovis.get('ovis_extraction', 0):.2f}s | DotsOCR {ovis.get('dots_figure_extraction', 0):.2f}s (concurrent)"
                )
                print(
                    f"  4. Total figure time:   {timing_info.get('ovis_figure_processing', 0):.2f}s ({ovis.get('num_figures', 0)} figures, {ovis.get('num_table_form_figures', 0)} TABLE/FORM)"
                )
                print(
                    f"  Figure OCR Token usage: in={ovis.get('input_tokens', 0)} out={ovis.get('output_tokens', 0)}"
                )
            return outputs
        except Exception:
            import traceback

            traceback.print_exc()
            raise

    @function(
        image=ocr_modal_lightweight_image,
        timeout=30 * 60,
        cpu=3,
        memory=MEMORY_IN_GB,
        ephemeral_disk=2,
        # No GPU needed - using Modal for inference
        secrets=SECRETS,
        retries=Retries(max_retries=2),
        max_containers=200,
        min_containers=int(os.getenv("TENSORLAKE_MIN_CONTAINERS", "0")),
    )
    def run(self, parse_result: ParseResult) -> ParseResult | dict:

        # Store context and parse_result for progress updates
        ctx: RequestContext = RequestContext.get()

        self._parse_result = parse_result
        self._request_id = ctx.request_id

        image_dimensions = ImageDimensions(
            min_pixels=3136,
            max_pixels=11289600,
            target_dpi=200,
            upgrade_image_dpi=True,
        )

        # Use the BatchProcessor's run_batch_processing method
        parse_result = self.run_batch_processing(ctx, parse_result, image_dimensions)

        # Optional: header correction
        if parse_result.request.xpage_header_detection:
            try:
                parse_result = correct_document_headers(
                    parse_result, api_key=os.getenv("OPENAI_API_KEY")
                )
            except RequestException:
                raise
            except Exception as e:
                print(f"[OPOT] Header correction skipped: {e}")

        # Node-by-node routing decisions
        if should_route_to_table_merging(parse_result.request, parse_result):
            print("🔀 DotsOCRCloudGPUTask → TableMerging")
            return TableMerging().run.future(parse_result)

        elif on_prem_ocr_should_go_to_output_formatter(parse_result.request, parse_result):
            print("🔀 DotsOCRCloudGPUTask → OutputFormatter")
            return format_final_output(parse_result)

        elif on_premise_ocr_should_go_to_vlm_extraction(parse_result.request, parse_result):
            print("🔀 DotsOCRCloudGPUTask → VLMExtractionTask")
            return VLMExtractionTask().run.future(parse_result)

        elif on_premise_ocr_should_go_to_structured_extraction(parse_result.request, parse_result):
            print("🔀 DotsOCRCloudGPUTask → StructuredExtraction")
            return StructuredExtraction().run.future(parse_result)

        else:
            print("🔀 DotsOCRCloudGPUTask → OutputFormatter")
            return format_final_output(parse_result)

    async def process_batch(self, processing_batch, batch_number):
        """
        Process a batch of page images using Modal inference.
        Implementation of BatchProcessor.process_batch()
        """
        batch_results = []

        page_numbers = processing_batch.page_numbers
        # Always send original bytes + type to Modal; SPC runs inside Modal
        req = self._parse_result.request
        file_bytes = (
            req.file_bytes.encode("utf-8")
            if isinstance(req.file_bytes, str)
            else (req.file_bytes or b"")
        )
        file_type = FILE_TYPE_MAPPING.get(req.mime_type, "pdf")
        figure_ocr_prompt = req.figure_ocr_prompt  # Get custom figure OCR prompt if provided
        include_image_in_output = req.include_images  # Get flag for including image data
        detect_barcode = req.detect_barcode  # Get flag for barcode detection/decoding
        key_value_extraction = req.key_value_extraction
        print(
            f"Running Modal inference for batch {batch_number} via SPC inside Modal ({file_type})"
        )
        try:
            modal_outputs = await self._try_modal_inference_from_bytes(
                file_bytes,
                file_type,
                page_numbers,
                figure_ocr_prompt=figure_ocr_prompt,
                include_image_in_output=include_image_in_output,
                detect_barcode=detect_barcode,
                key_value_extraction=key_value_extraction,
                request_id=self._request_id,
            )
        except Exception as e:
            raise RequestException(f"Model03 GPU inference failed: {e}") from e
        batch_results.extend(modal_outputs)

        return batch_results
