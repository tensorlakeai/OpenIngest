# SPDX-License-Identifier: Apache-2.0
"""
Figure summarization task using the Ovis model.

Alternative to VLMExtractionTask that uses Ovis instead of Gemini, with batch
processing for all figures in a document.
"""

import os

from tensorlake.applications import function, Retries, cls, RequestContext
from tensorlake.applications import RequestError as RequestException
from tensorlake_docai.models.intermediate_objects import ParseResult
from tensorlake_docai.vlm.workflow_images import ocr_modal_lightweight_image
from tensorlake_docai.pipeline.api import PageFragmentType
from tensorlake_docai.vlm.cloud import VLMExtractionTask
from tensorlake_docai.pipeline.output_formatter import format_final_output
from tensorlake_docai.extraction.structured_extraction_functions import StructuredExtraction
from tensorlake_docai.pipeline.routing import (
    vlm_extraction_should_go_to_structured_extraction,
    on_premise_ocr_should_go_to_vlm_extraction,
)
from tensorlake_docai.ocr.utils import (
    BatchProcessor,
    collect_figure_inputs_from_page,
    process_all_figures_batch,
)

SECRETS = [
    "AWS_ACCESS_KEY_ID",
    "AWS_SECRET_ACCESS_KEY",
    "AWS_REGION",
    "MODAL_TOKEN_ID",
    "MODAL_TOKEN_SECRET",
]

MEMORY_IN_GB = 16

# Fragment types for summarization
FIGURE_FRAGMENT_TYPES = [
    PageFragmentType.FIGURE,
]


@cls()
class OvisSummarizationTask(BatchProcessor):
    def __init__(self):
        super().__init__()
        BatchProcessor.__init__(self, batch_size=25, memory_gb=MEMORY_IN_GB)

        # Token tracking for summarization
        self.summarization_input_tokens = 0
        self.summarization_output_tokens = 0

        # Collections for batch processing all figures at once
        self.all_figure_inputs = []
        self.all_figure_metadata = []

    async def _try_modal_summarization(self, batch_inputs, user_prompt):
        """
        Try to use Modal GPU for Ovis summarization inference.

        Args:
            batch_inputs: List of prepared inputs for Ovis
            user_prompt: User prompt for summarization

        Returns:
            List of raw text outputs or None if Modal fails
        """
        try:
            # Lazy import to avoid module import errors when not used
            from tensorlake_docai.modal_runtimes.dots_ocr_cloud_gpu import (
                process_figures_summarization,
            )
            import time

            print(f"🚀 Using Modal GPU for Ovis summarization on {len(batch_inputs)} elements")

            modal_start = time.time()
            raw_outputs, input_tokens, output_tokens = await process_figures_summarization(
                batch_inputs, user_prompt
            )
            modal_end = time.time()
            print(f"✅ Modal GPU summarization completed in {modal_end - modal_start:.2f}s")

            return raw_outputs, input_tokens, output_tokens

        except Exception as e:
            print(f"⚠️  Modal GPU summarization failed: {e}")
            return None, 0, 0

    def should_preserve_existing_pages(self) -> bool:
        """
        VLM tasks modify existing page layouts in place rather than creating new ones.
        """
        return True

    def process_batch(self, ctx: RequestContext, page_images_dict, scale_factor, batch_number):
        """
        Process a batch of page images for summarization.
        Implementation of BatchProcessor.process_batch()

        Args:
            page_images_dict: Dictionary mapping page numbers to images
            scale_factor: Scale factor used for image conversion
            batch_number: Batch number for logging

        Returns:
            List of PageLayout objects (unchanged, since summarization modifies elements in place)
        """

        # Collect figure inputs from this batch (don't process yet)
        batch_figure_count = 0
        for page_layout in self._parse_result.document_layout.pages:
            if page_layout.page_number not in page_images_dict:
                continue

            page_image = page_images_dict[page_layout.page_number]

            # To collect figure inputs from this page
            keep_all = self._parse_result.request.figure_summarization
            batch_inputs, batch_metadata = collect_figure_inputs_from_page(
                page_layout,
                page_image,
                scale_factor,
                page_layout.page_number,
                keep_all_figures=keep_all,
            )

            # Add to global collections for processing at the end
            self.all_figure_inputs.extend(batch_inputs)
            self.all_figure_metadata.extend(batch_metadata)
            batch_figure_count += len(batch_inputs)

        print(f"Batch {batch_number}: Collected {batch_figure_count} figures for later processing")

        # Return the pages that were processed in this batch for counting
        processed_pages = [
            page_layout
            for page_layout in self._parse_result.document_layout.pages
            if page_layout.page_number in page_images_dict
        ]
        return processed_pages

    def _process_all_collected_figures(self):
        """
        Process all collected figures from all batches in one go.
        """
        if not self.all_figure_inputs:
            print("No figures collected for processing")
            return

        print(f"\n=== Processing {len(self.all_figure_inputs)} collected figures in one batch ===")

        # Define async inference function that uses Modal
        async def modal_inference_function(batch_inputs):
            try:
                # Lazy import to avoid module import errors when not used
                from tensorlake_docai.modal_runtimes.dots_ocr_cloud_gpu import (
                    process_figures_summarization,
                )
                import time

                print(f"🚀 Using Modal GPU for Ovis summarization on {len(batch_inputs)} figures")

                modal_start = time.time()
                raw_outputs, input_tokens, output_tokens = await process_figures_summarization(
                    batch_inputs, self.user_prompt
                )
                modal_end = time.time()
                print(f"✅ Modal GPU summarization completed in {modal_end - modal_start:.2f}s")

                # Update token tracking
                self.summarization_input_tokens += input_tokens
                self.summarization_output_tokens += output_tokens

                return raw_outputs

            except Exception as e:
                print(f"⚠️  Modal GPU summarization failed: {e}")
                print("⚠️  Continuing without figure summarization to preserve OCR results")
                return []  # Return empty results, don't raise exception

        # Process all figures using the existing utility function with sub-batching for memory management
        process_all_figures_batch(
            self.all_figure_inputs,
            self.all_figure_metadata,
            modal_inference_function,
            subbatch_size=25,
        )

        # Update elements with llm_summary field (not just ocr_text/markdown)
        for metadata in self.all_figure_metadata:
            element = metadata["element"]
            if hasattr(element, "ocr_text") and element.ocr_text:
                # Move the text to llm_summary field for consistency
                element.llm_summary = element.ocr_text
                # Also add to markdown for debugging
                element.markdown = f"{element.markdown or ''}\n\n**Summary:** {element.ocr_text}"

        print(
            f"✓ All figure summarization completed. Total tokens - Input: {self.summarization_input_tokens}, Output: {self.summarization_output_tokens}"
        )

    @function(
        image=ocr_modal_lightweight_image,
        timeout=30 * 60,  # 30 minutes
        cpu=2,
        memory=16,
        ephemeral_disk=2,
        secrets=SECRETS,
        retries=Retries(max_retries=2),
        min_containers=int(os.getenv("TENSORLAKE_MIN_CONTAINERS", "0")),
    )
    def run(self, parse_result: ParseResult) -> ParseResult:
        # Initialize token tracking and figure collections at the start of each run
        self.summarization_input_tokens = 0
        self.summarization_output_tokens = 0
        self.all_figure_inputs = []
        self.all_figure_metadata = []

        if parse_result.request.mime_type.startswith("text/"):
            # For text files, decide if we need SE or can go directly to output
            if vlm_extraction_should_go_to_structured_extraction(parse_result.request):
                print("🔀 OnPremiseSummarization (text file) → StructuredExtraction")
                return StructuredExtraction().run.future(parse_result)
            else:
                print("🔀 OnPremiseSummarization (text file) → OutputFormatter")
                return format_final_output(parse_result)

        # for on-prem ocr model, we always run figure summarization
        # The page layouts should already exist from the previous OCR task
        if not parse_result.document_layout.pages:
            raise RequestException(
                "No page layouts found for summarization. OCR task should run before figure summarization."
            )

        # Store user prompt and parse_result for use in process_batch
        self.user_prompt = (
            parse_result.request.figure_summarization_prompt
            or "If this is a form/document, extract ALL key-value pairs including empty fields, checkboxes (checked/unchecked), and any text. Format as 'Field: Value' pairs. If not a form, summarize the image with all visible text. Be thorough - don't miss anything. Be precise, do not output anything irrelevant. Do not include classification output."  # default prompt from ocr task
        )
        self._parse_result = parse_result

        # Use the BatchProcessor's run_batch_processing method (same as OCR task)
        # Figure collection will happen within each batch in process_batch()
        ctx: RequestContext = RequestContext.get()
        parse_result = self.run_batch_processing(ctx, parse_result)

        # Process all collected figures in one batch after all pages are processed
        try:
            self._process_all_collected_figures()
        except Exception as e:
            print(f"⚠️  Figure summarization failed but continuing with OCR results: {e}")
            # Continue execution - don't let figure processing failure break the entire workflow

        # Update usage with summarization token information
        if parse_result.usage:
            # Add summarization token usage
            parse_result.usage.summarization_input_tokens_used = (
                parse_result.usage.summarization_input_tokens_used or 0
            ) + self.summarization_input_tokens
            parse_result.usage.summarization_output_tokens_used = (
                parse_result.usage.summarization_output_tokens_used or 0
            ) + self.summarization_output_tokens
        else:
            # Create new usage object
            from tensorlake_docai.pipeline.api import Usage

            parse_result.usage = Usage(
                pages_parsed=0,  # Will be set by other workflow components
                extraction_input_tokens_used=0,
                extraction_output_tokens_used=0,
                summarization_input_tokens_used=self.summarization_input_tokens,
                summarization_output_tokens_used=self.summarization_output_tokens,
            )

        print(
            f"Total on-premise summarization tokens used (estimated) - Input: {self.summarization_input_tokens}, Output: {self.summarization_output_tokens}"
        )

        # Node-by-node routing decisions
        # TODO: Should we add a not to vlm extraction task?
        if on_premise_ocr_should_go_to_vlm_extraction(parse_result.request, parse_result):
            print("🔀 OnPremiseSummarization → VLMExtraction")
            return VLMExtractionTask().run.future(parse_result)
        elif vlm_extraction_should_go_to_structured_extraction(parse_result.request):
            print("🔀 OnPremiseSummarization → StructuredExtraction")
            return StructuredExtraction().run.future(parse_result)
        else:
            print("🔀 OnPremiseSummarization → OutputFormatter")
            return format_final_output(parse_result)
