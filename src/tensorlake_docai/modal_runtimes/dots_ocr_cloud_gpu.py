# SPDX-License-Identifier: Apache-2.0
import modal
from tensorlake_docai.prompts.dotsocr_prompts import (
    DOTSOCR_LAYOUT_PROMPT,
    DOTSOCR_TABLE_PROMPT,
    FIGURE_CLASSIFICATION_PROMPT,
    FIGURE_CHART_EXTRACTION_PROMPT,
    FIGURE_DIAGRAM_EXTRACTION_PROMPT,
    FIGURE_FORM_EXTRACTION_PROMPT,
    FIGURE_TABLE_EXTRACTION_PROMPT,
    FIGURE_CAPTION_PROMPT,
)
from PIL import Image
import os

from tensorlake_docai.ocr.utils import (
    DEPLOYMENT_APP_NAME,
    detect_consecutive_repetition,
    create_masked_image,
    merge_partial_outputs,
    modal_environment_name,
    scale_bbox_to_original_coordinates,
    create_page_elements_from_dotsocr_output,
)

Image.MAX_IMAGE_PIXELS = None

# Container concurrency configuration
DOTS_OCR_MAX_CONCURRENT_REQUESTS = 5
DOTS_OCR_TARGET_CONCURRENT_REQUESTS = 4
PDF_RENDER_PROCESS_POOL_SIZE = DOTS_OCR_MAX_CONCURRENT_REQUESTS  # Match container concurrency

# Ovis container concurrency configuration
OVIS_MAX_CONCURRENT_REQUESTS = 20
OVIS_TARGET_CONCURRENT_REQUESTS = 15

# PDF rendering configuration
PDF_RENDER_TARGET_DPI = 200
PDF_RENDER_SCALE_FACTOR = PDF_RENDER_TARGET_DPI / 72.0
PDF_RENDER_BATCH_SIZE = 20
PDF_RENDER_MIN_PIXELS = 3136
PDF_RENDER_MAX_PIXELS = 11289600  # ~11.3 megapixels (matches simple_page_creator.py)

flash_attn_release = "https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3/flash_attn-2.8.3+cu12torch2.9cxx11abiTRUE-cp312-cp312-linux_x86_64.whl"

DOTSOCR_MODEL_DIR = "/models/dots.mocr"
OVIS_MODEL_DIR = "/models/Ovis2.5-9B"


def _bake_model_weights():
    """Download DotsOCR and Ovis weights from HF Hub into the image at build time.

    Baking weights into the image layer (vs. downloading at @enter) makes cold
    starts fast and removes the need for a pre-seeded Modal Volume.
    """
    from huggingface_hub import snapshot_download

    snapshot_download(repo_id="rednote-hilab/dots.mocr", local_dir=DOTSOCR_MODEL_DIR)
    snapshot_download(repo_id="AIDC-AI/Ovis2.5-9B", local_dir=OVIS_MODEL_DIR)


image = (
    modal.Image.from_registry("nvidia/cuda:12.8.1-cudnn-devel-ubuntu24.04", add_python="3.12")
    .apt_install("poppler-utils")
    .apt_install("libzbar0")
    .apt_install("default-jre")
    .pip_install("zxing==1.0.3")
    .pip_install("vllm==0.16.0")
    .pip_install(flash_attn_release, pre=True)
    .pip_install("Pillow")
    .pip_install("numpy")
    .pip_install("pdf2image")
    .pip_install("pypdf")
    .pip_install("PyMuPDF")
    .pip_install("boto3")
    .pip_install("cryptography==46.0.5")
    .pip_install("huggingface_hub")
    .pip_install("tensorlake")
    .pip_install("pyzbar==0.1.9")
    .pip_install("markdownify")
    .run_function(_bake_model_weights)
    .add_local_python_source("simple_page_creator")
    .add_local_python_source("output_cleaner")
    .add_local_python_source("image_preprocessing_utils")
    .add_local_python_source("workflow_utils")
    .add_local_python_source("intermediate_objects")
    .add_local_python_source("layout_objects")
    .add_local_python_source("api")
    .add_local_python_source("dotsocr_prompts")
    .add_local_python_source("on_premise_ocr_utils")
)

app = modal.App(DEPLOYMENT_APP_NAME)


# Module-level worker function for multiprocessing PDF rendering
def render_pdf_pages_worker(pdf_bytes, subrange, dims_dict):
    """Worker function that runs in separate process to avoid GIL blocking"""
    from tensorlake_docai.pipeline.simple_page_creator import SimplePageCreator, ImageDimensions
    import io

    dims = ImageDimensions(**dims_dict)
    spc = SimplePageCreator(
        scale_factor=PDF_RENDER_SCALE_FACTOR, batch_size=PDF_RENDER_BATCH_SIZE, memory_gb=None
    )
    results = {}

    for batch in spc._iter_batches_pdf(pdf_bytes, subrange, dims):
        for p, img in batch.page_images.items():
            # Serialize PIL image to bytes for inter-process transfer
            img_bytes = io.BytesIO()
            img.save(img_bytes, format="PNG")
            img_bytes.seek(0)

            results[p] = {
                "img_bytes": img_bytes.read(),
                "size": img.size,
                "scale_factor": batch.scale_factor,
                "pdf_size": batch.original_sizes.get(p),
            }
    return results


@app.cls(
    image=image,
    gpu="H100",
    retries=2,
    # max_containers=3,
    timeout=30 * 60,
    cpu=4.0,
    memory=32768,  # 32 GB in MiB (32 * 1024)
    scaledown_window=120,
    min_containers=1,
)
@modal.concurrent(
    max_inputs=DOTS_OCR_MAX_CONCURRENT_REQUESTS, target_inputs=DOTS_OCR_TARGET_CONCURRENT_REQUESTS
)
class DotsOCRInference:
    """
    Modal class for DotsOCR inference with model caching.

    The model is loaded once per container using @enter, and then reused
    for multiple inference calls, dramatically reducing overhead.
    """

    @modal.enter()
    def load_model(self):
        # ---- FORCE CUDA INIT (vLLM 0.12+ Modal fix) ----
        import torch

        assert torch.cuda.is_available(), "CUDA not available in Modal container"
        torch.cuda.set_device(0)
        torch.cuda.init()
        torch.cuda.synchronize()
        print("✅ CUDA initialized early for vLLM")
        # -----------------------------------------------

        """Load ONE async vLLM engine that handles all requests"""
        import sys
        from vllm import AsyncEngineArgs, AsyncLLMEngine
        from transformers import AutoTokenizer
        from concurrent.futures import ProcessPoolExecutor

        # Initialize shared process pool for PDF rendering (avoids GIL blocking)
        self.render_executor = ProcessPoolExecutor(max_workers=PDF_RENDER_PROCESS_POOL_SIZE)
        print(
            f"✅ PDF rendering process pool initialized with {PDF_RENDER_PROCESS_POOL_SIZE} workers"
        )

        self.model_dir = DOTSOCR_MODEL_DIR

        # Custom modeling files live alongside the weights; trust_remote_code needs them on sys.path.
        if self.model_dir not in sys.path:
            sys.path.insert(0, self.model_dir)

        # Initialize the async engine (this is the expensive operation we want to cache)
        print(f"initializing DotsOCR AsyncLLM from: {self.model_dir}")
        engine_args = AsyncEngineArgs(
            model=self.model_dir,
            trust_remote_code=True,
            dtype="bfloat16",
            max_num_batched_tokens=32768,
            enable_chunked_prefill=True,
            max_num_seqs=32,  # vLLM's internal limit
            max_model_len=28800,
            gpu_memory_utilization=0.85,
            limit_mm_per_prompt={"image": 1},
            # enable_prefix_caching=True,
        )
        self.llm = AsyncLLMEngine.from_engine_args(engine_args)

        self.tokenizer = AutoTokenizer.from_pretrained(self.model_dir, trust_remote_code=True)

        # Cache Ovis class reference to avoid repeated Cls.from_name() lookups
        print("Caching Ovis class reference for cross-container calls...")
        self.ovis_cls = modal.Cls.from_name(
            DEPLOYMENT_APP_NAME,
            "OvisInference",
            environment_name=modal_environment_name(),
        )

        print("AsyncLLM engine loaded - ready for concurrent async requests")

    def _check_repetition_during_generation(self, current_text: str, context: str = "") -> bool:
        """
        Check if current generation shows consecutive repetition patterns.

        Args:
            current_text: Current generated text
            context: Context string for logging (e.g., "Page 2")

        Returns:
            True if repetition detected, False otherwise
        """
        # Need at least 2000 characters to check
        if len(current_text) < 2000:
            return False

        if detect_consecutive_repetition(current_text):
            print(f"⚠️ {context}: Consecutive repetition detected in last 2000 characters")
            return True

        return False

    async def _generate_with_repetition_detection(
        self, img, formatted_prompt, sampling_params, request_id: str, context: str = ""
    ) -> tuple[str, bool, dict]:
        """
        Run vLLM generation with real-time repetition detection.

        Args:
            img: PIL Image for generation
            formatted_prompt: Formatted prompt string
            sampling_params: vLLM SamplingParams
            request_id: Unique request ID
            context: Context string for logging (e.g., "Page 2")

        Returns:
            Tuple of (result_text, stopped_early, stats) where stats contains
            image_size, prompt_tokens, output_tokens, ttft_s, total_s, tok_per_s.
        """
        import asyncio
        import time

        result_text = ""
        stopped_early = False
        stats: dict = {
            "image_size": f"{img.size[0]}x{img.size[1]}",
            "prompt_tokens": 0,
            "output_tokens": 0,
            "ttft_s": 0.0,
            "total_s": 0.0,
            "tok_per_s": 0.0,
        }

        print(
            f"⏱️ {context}: image={img.size[0]}x{img.size[1]}px, prompt_len={len(formatted_prompt)} chars"
        )

        # Track how many chars were present at the last repetition check so we
        # only run the O(n²) scan every 500 new chars instead of every token.
        # Scanning every token blocks the event loop and starves other concurrent
        # page coroutines sharing the same Modal container event loop.
        last_checked_len = 0

        t_start = time.time()
        t_first_token = None
        ttft_raw = 0.0  # unrounded, used for accurate decode_time calculation

        gen = self.llm.generate(
            prompt={"prompt": formatted_prompt, "multi_modal_data": {"image": img}},
            sampling_params=sampling_params,
            request_id=request_id,
        )

        # Async iterate over the generator with timeout; gen.aclose() lives only
        # in the finally block so it is called exactly once regardless of how we exit.
        try:
            async with asyncio.timeout(240):
                async for output in gen:
                    # Use token_ids (not .text) to detect the first token — .text can be
                    # empty for leading tokens (e.g. BOS, multi-byte chars), which would
                    # silently delay the TTFT timestamp and overestimate latency.
                    if t_first_token is None and output.outputs and output.outputs[0].token_ids:
                        t_first_token = time.time()
                        ttft_raw = t_first_token - t_start
                        stats["prompt_tokens"] = (
                            len(output.prompt_token_ids) if output.prompt_token_ids else 0
                        )
                        stats["ttft_s"] = round(ttft_raw, 2)
                        print(
                            f"⏱️ {context}: TTFT={stats['ttft_s']}s, prompt_tokens={stats['prompt_tokens']}"
                        )
                    if output.finished:
                        result_text = output.outputs[0].text
                        output_tokens = (
                            len(output.outputs[0].token_ids) if output.outputs[0].token_ids else 0
                        )
                        total_time = time.time() - t_start
                        decode_time = total_time - ttft_raw  # use raw float to avoid rounding error
                        tok_per_sec = output_tokens / decode_time if decode_time > 0 else 0.0
                        stats["output_tokens"] = output_tokens
                        stats["total_s"] = round(total_time, 2)
                        stats["tok_per_s"] = round(tok_per_sec, 0)
                        print(
                            f"⏱️ {context}: total={total_time:.2f}s, output_tokens={output_tokens}, decode={decode_time:.2f}s, {tok_per_sec:.0f} tok/s"
                        )
                    else:
                        current_text = output.outputs[0].text
                        # Throttle: only scan when 500+ new chars have accumulated.
                        if len(current_text) - last_checked_len >= 500:
                            last_checked_len = len(current_text)
                            if self._check_repetition_during_generation(current_text, context):
                                result_text = current_text
                                stopped_early = True
                                break  # gen.aclose() called in finally below
        finally:
            await gen.aclose()

        return result_text, stopped_early, stats

    async def _attempt_recovery_with_crop(
        self,
        original_text: str,
        img,
        page_num: int,
        base_request_id: str,
        formatted_prompt: str,
        sampling_params,
        pdf_sizes: dict,
    ):
        """
        Recovery strategy: Iteratively mask and retry until no repetition detected.

        Args:
            original_text: Partial output from first generation (layout_all with content)
            img: Original PIL Image
            page_num: Page number
            base_request_id: Base request ID for generating retry ID
            formatted_prompt: Formatted prompt for generation
            sampling_params: vLLM SamplingParams
            pdf_sizes: Dict of page numbers to PDF sizes

        Returns:
            Merged PageLayout if successful, None otherwise
        """
        print(f"🔄 Page {page_num}: Attempting iterative recovery with masking")

        from tensorlake_docai.postprocess.output_cleaner import OutputCleaner

        cleaner = OutputCleaner()

        # Accumulate all partial outputs from iterations
        accumulated_elements = []
        max_iterations = 5
        iteration = 0

        # Start with original partial output (we know it had repetition)
        partial_elements = cleaner.clean_model_output(original_text)

        # Mark last element as Picture - it had repetitive generation
        if partial_elements:
            partial_elements[-1]["category"] = "Picture"
            partial_elements[-1]["text"] = ""
            print(
                f"   Iteration 0: Marked last element (bbox {partial_elements[-1].get('bbox')}) as Picture for Ovis"
            )

        accumulated_elements.extend(partial_elements)
        print(f"   Iteration 0 (original): {len(partial_elements)} elements")

        # Iteratively mask and retry until no repetition or max iterations
        while iteration < max_iterations:
            iteration += 1

            # Create masked image from all accumulated elements
            masked_img, masked_count = create_masked_image(img, accumulated_elements)
            print(f"   Iteration {iteration}: Masked {masked_count} regions, retrying...")

            # Run layout_all on masked image
            retry_request_id = f"{base_request_id}_iter{iteration}"
            retry_text, stopped_early, _ = await self._generate_with_repetition_detection(
                masked_img,
                formatted_prompt,
                sampling_params,
                retry_request_id,
                context=f"Page {page_num} Iter{iteration}",
            )

            if not retry_text:
                print(f"   ⚠️ Iteration {iteration} failed - using accumulated results")
                break

            # Parse new output
            new_elements = cleaner.clean_model_output(retry_text)

            # Debug: Print all detected elements before filtering
            print(
                f"   Iteration {iteration}: Detected {len(new_elements)} elements with bboxes: {[elem.get('bbox') for elem in new_elements]}"
            )

            # Calculate total content length BEFORE clearing text
            total_content_length = sum(len(elem.get("text", "")) for elem in new_elements)

            # Mark last element as Picture if repetition detected
            marked_idx = None
            if stopped_early and new_elements:
                new_elements[-1]["category"] = "Picture"
                new_elements[-1]["text"] = ""  # Clear after calculating content length
                marked_idx = len(new_elements) - 1
                print(
                    f"   Iteration {iteration}: Marked last element (bbox {new_elements[-1].get('bbox')}) as Picture for Ovis"
                )

            # Process elements: filter spurious detections from masked images
            valid_elements = []
            spurious_count = 0
            for idx, elem in enumerate(new_elements):
                category = elem.get("category", "")
                bbox = elem.get("bbox", [])

                # Skip elements with 2+ zero coordinates - these are spurious full-page detections
                # on masked images (DotsOCR detecting the masked region as a new element)
                # Legitimate layout elements rarely have exact 0 coordinates
                # Check for both int 0 and float 0.0
                if len(bbox) == 4 and iteration >= 1 and idx != marked_idx:
                    zero_count = sum(
                        1 for coord in bbox if coord == 0 or coord == 0.0 or abs(coord) < 0.01
                    )
                    if zero_count >= 2:
                        spurious_count += 1
                        print(
                            f"   Iteration {iteration}: Skipping spurious element with {zero_count} zero coords (bbox {bbox})"
                        )
                        continue

                # Skip spurious full-page figures from late iterations (DotsOCR sees mostly blank)
                # But DON'T skip the Picture/Table we intentionally marked
                if category == "Picture" and iteration >= 3 and idx != marked_idx:
                    if len(bbox) == 4:
                        elem_area = (bbox[2] - bbox[0]) * (bbox[3] - bbox[1])
                        page_area = img.width * img.height
                        coverage = elem_area / page_area if page_area > 0 else 0
                        if coverage > 0.5:
                            spurious_count += 1
                            continue

                valid_elements.append(elem)

            if spurious_count > 0:
                print(
                    f"   Iteration {iteration}: Skipped {spurious_count} spurious full-page figures"
                )

            print(f"   Iteration {iteration}: {len(valid_elements)} elements total")

            # Stop if iteration generated very little content (< 100 chars total)
            # This usually means we've masked everything and model sees blank page
            if total_content_length < 100 and iteration > 1:
                print(
                    f"   ⚠️ Iteration {iteration}: Generated very little content ({total_content_length} chars), stopping"
                )
                break

            # Add valid elements to accumulated list
            accumulated_elements.extend(valid_elements)

            # Check if we're done
            if not stopped_early:
                print(f"   ✓ Iteration {iteration}: No repetition detected, success!")
                break
            else:
                print(f"   ⚠️ Iteration {iteration}: Still has repetition, continuing...")

        # Merge all accumulated elements (remove duplicates, keep best content)
        merged_elements = merge_partial_outputs(accumulated_elements)

        # Count final element types
        figure_count = sum(1 for elem in merged_elements if elem.get("category") == "Picture")
        print(f"   Final merge: {len(merged_elements)} elements ({figure_count} figures for Ovis)")

        # Convert to PageLayout
        from tensorlake_docai.models.layout_objects import PageLayout

        pdf_size = pdf_sizes.get(page_num, img.size)

        # Scale from image coordinates to PDF coordinates
        scale_bbox_to_original_coordinates(merged_elements, img.size, pdf_size)

        # Create page elements
        page_elements = create_page_elements_from_dotsocr_output(merged_elements, page_num)

        # Create final layout
        page_layout = PageLayout(
            elements=page_elements,
            shape=(int(pdf_size[0]), int(pdf_size[1])),
            page_number=page_num,
            page_dimensions={"width": int(pdf_size[0]), "height": int(pdf_size[1])},
        )

        return page_layout

    @staticmethod
    def _crop_with_padding(image, bbox, sx, sy, padding=0):
        """
        Crop image using PDF bbox coordinates with optional padding.

        Args:
            image: PIL Image to crop from
            bbox: Bounding box in PDF coordinates (x1, y1, x2, y2)
            sx: X-axis scaling factor (image_width / pdf_width)
            sy: Y-axis scaling factor (image_height / pdf_height)
            padding: Number of pixels to add as padding on all sides

        Returns:
            Cropped PIL Image or None if invalid crop
        """
        x1 = int(bbox[0] * sx)
        y1 = int(bbox[1] * sy)
        x2 = int(bbox[2] * sx)
        y2 = int(bbox[3] * sy)

        # Apply padding
        if padding > 0:
            x1 = max(0, x1 - padding)
            y1 = max(0, y1 - padding)
            x2 = min(image.width, x2 + padding)
            y2 = min(image.height, y2 + padding)

        if x2 > x1 and y2 > y1:
            return image.crop((x1, y1, x2, y2))
        return None

    async def _run_dots_figure_inference(self, img, prompt: str, request_id: str) -> str:
        """Run DotsOCR inference on a single cropped figure image with the given prompt."""
        import asyncio
        from vllm import SamplingParams
        from vllm.v1.engine.exceptions import EngineDeadError

        prompt_str = f"<|img|><|imgpad|><|endofimg|>{prompt}"
        messages = [{"role": "user", "content": prompt_str}]
        formatted_prompt = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        sampling_params = SamplingParams(
            temperature=0.0, top_p=1.0, top_k=0, max_tokens=8192, repetition_penalty=1.1
        )
        result_text = ""
        gen = self.llm.generate(
            prompt={"prompt": formatted_prompt, "multi_modal_data": {"image": img}},
            sampling_params=sampling_params,
            request_id=request_id,
        )
        try:
            async with asyncio.timeout(240):
                async for output in gen:
                    if output.finished:
                        result_text = output.outputs[0].text
        except EngineDeadError:
            print(
                f"🔴 FATAL: EngineDeadError in DotsOCR figure inference {request_id} - forcing container restart"
            )
            import traceback

            traceback.print_exc()
            os._exit(1)
        finally:
            await gen.aclose()
        return result_text

    async def _process_figures_with_ovis(
        self,
        layouts,
        images_by_page,
        figure_ocr_prompt=None,
        debug_save=False,
        include_image_in_output=False,
        detect_barcode=False,
        key_value_extraction=False,
        request_id: str | None = None,
    ):
        """
        Collect all figures from layouts, crop them, and call Ovis for OCR.
        Updates the figure elements in place with OCR text.

        Args:
            layouts: List of PageLayout objects
            images_by_page: Dict mapping page numbers to PIL images
            figure_ocr_prompt: Optional custom prompt for figure OCR
            debug_save: If True, save cropped images to debug volume
            include_image_in_output: If True, encode cropped images as base64 and attach to elements
            detect_barcode: If True, decode barcodes identified by Ovis
            request_id: Optional request ID from upstream workflow for logging and tracing
        """
        import os
        import time
        from tensorlake_docai.pipeline.api import PageFragmentType

        # Collect all figure elements with their metadata
        figures_to_process = []
        figure_elements = []
        figure_metadata = []

        for layout in layouts:
            page_num = layout.page_number
            if page_num not in images_by_page:
                continue

            page_image = images_by_page[page_num]
            # Derive PDF → image scaling from actual sizes to avoid relying on scale_factor
            pdf_width, pdf_height = (
                layout.shape
                if getattr(layout, "shape", None)
                else (page_image.width, page_image.height)
            )
            sx = page_image.width / pdf_width if pdf_width else 1.0
            sy = page_image.height / pdf_height if pdf_height else 1.0

            figure_count = 0

            for element in layout.elements:
                if element.fragment_type == PageFragmentType.FIGURE:
                    figure_count += 1
                    bbox = element.bbox  # (x1_pdf, y1_pdf, x2_pdf, y2_pdf)

                    cropped_img = self._crop_with_padding(page_image, bbox, sx, sy, padding=0)
                    if cropped_img:
                        figures_to_process.append(cropped_img)
                        figure_elements.append(element)
                        figure_metadata.append(
                            {
                                "page": page_num,
                                "figure": figure_count,
                                "bbox": bbox,
                                "sx": sx,
                                "sy": sy,
                                "padded_crop": (
                                    self._crop_with_padding(page_image, bbox, sx, sy, padding=10)
                                    if detect_barcode
                                    else None
                                ),
                            }
                        )

        if not figures_to_process:
            print("No figures found for OCR processing")
            return {}

        print(f"Collected {len(figures_to_process)} figures for Ovis OCR")

        # Save cropped images for debugging if requested
        if debug_save:
            try:
                input_id = (
                    modal.current_input_id()
                )  # Use unique input ID to avoid collisions with concurrent requests
            except Exception:
                # Fallback to timestamp if current_input_id() not available
                input_id = int(time.time())
            debug_dir = f"/tmp/debug_figures/figures_{input_id}"
            os.makedirs(debug_dir, exist_ok=True)
            for img, meta in zip(figures_to_process, figure_metadata):
                img.save(f"{debug_dir}/page{meta['page']}_fig{meta['figure']}.png")
            print(f"Debug: Saved {len(figures_to_process)} cropped images to {debug_dir}")

        # Release full-resolution page images — all crops are already collected above.
        # This frees potentially GBs of memory before the long Ovis inference call.
        images_by_page.clear()

        # Prepare batch inputs for Ovis
        t_prep_start = time.time()
        batch_inputs = [{"multi_modal_data": {"image": img}} for img in figures_to_process]
        t_prep_end = time.time()
        batch_prep_time = t_prep_end - t_prep_start
        print(f"⏱️ Batch input preparation: {batch_prep_time:.3f} seconds")

        # Two-phase figure processing:
        #   Phase 1 – Ovis classify-only (all figures)
        #   Phase 2 – Ovis extract (CHART/DIAGRAM/OTHER/BARCODE) concurrent with
        #             DotsOCR extract (TABLE/FORM)
        try:
            import asyncio as _asyncio
            import uuid as _uuid

            # Phase 1: classify all figures
            t_classify_start = time.time()
            (
                figure_types,
                cls_in_tokens,
                cls_out_tokens,
            ) = await self.ovis_cls().run_vllm_ovis_classify_only.remote.aio(
                batch_inputs,
                request_id=request_id,
            )
            t_classify_end = time.time()
            print(
                f"⏱️ Ovis classification: {t_classify_end - t_classify_start:.2f}s for {len(batch_inputs)} figures"
            )
            print(f"Classification results: {dict(sorted(figure_types.items()))}")

            table_form_indices = [
                idx for idx, ft in figure_types.items() if ft in ("TABLE", "FORM")
            ]
            print(
                f"→ {len(table_form_indices)} TABLE/FORM → DotsOCR, {len(batch_inputs) - len(table_form_indices)} others → Ovis"
            )

            # Phase 2: concurrent extraction
            async def _ovis_extract():
                t0 = time.time()
                result = await self.ovis_cls().run_vllm_ovis_figure_ocr.remote.aio(
                    batch_inputs,  # noqa: F821 — closure over enclosing method scope
                    figure_types,
                    request_id=request_id,
                    key_value_extraction=key_value_extraction,
                    figure_ocr_prompt=figure_ocr_prompt,
                    skip_types=["TABLE", "FORM"],
                )
                elapsed = time.time() - t0
                print(f"⏱️ Ovis extraction: {elapsed:.2f}s")
                return result, elapsed

            async def _dots_extract():
                if not table_form_indices:
                    return [], 0.0
                t0 = time.time()
                tasks = [
                    self._run_dots_figure_inference(
                        figures_to_process[idx],  # noqa: F821 — closure over enclosing method scope
                        DOTSOCR_TABLE_PROMPT,
                        f"dots_fig_{figure_types[idx].lower()}_{idx}_{_uuid.uuid4().hex[:8]}",
                    )
                    for idx in table_form_indices
                ]
                results = await _asyncio.gather(*tasks)
                elapsed = time.time() - t0
                print(
                    f"⏱️ DotsOCR figure extraction: {elapsed:.2f}s for {len(tasks)} TABLE/FORM figures"
                )
                return results, elapsed

            t_phase2_start = time.time()
            # return_exceptions=True so one failure doesn't discard the other's results
            ovis_raw, dots_raw = await _asyncio.gather(
                _ovis_extract(), _dots_extract(), return_exceptions=True
            )
            t_phase2_end = time.time()
            print(f"⏱️ Phase 2 concurrent extraction: {t_phase2_end - t_phase2_start:.2f}s")

            # Handle Ovis result — failure falls back to classification markers only
            if isinstance(ovis_raw, Exception):
                print(
                    f"⚠️ Ovis extraction failed (DotsOCR TABLE/FORM results preserved): {ovis_raw}"
                )
                ovis_result = [
                    f"FIGURE_TYPE: {figure_types.get(i, 'OTHER')}" for i in range(len(batch_inputs))
                ]
                ovis_in_tokens = ovis_out_tokens = 0
                ovis_timing_info = {"error": str(ovis_raw)}
                ovis_extract_elapsed = 0.0
            else:
                (
                    ovis_result,
                    ovis_in_tokens,
                    ovis_out_tokens,
                    ovis_timing_info,
                ), ovis_extract_elapsed = ovis_raw

            # Handle DotsOCR result — failure leaves TABLE/FORM as empty content
            if isinstance(dots_raw, Exception):
                print(f"⚠️ DotsOCR figure extraction failed: {dots_raw}")
                dots_results = [""] * len(table_form_indices)
                dots_extract_elapsed = 0.0
            else:
                dots_results, dots_extract_elapsed = dots_raw

            input_tokens = cls_in_tokens + ovis_in_tokens
            output_tokens = cls_out_tokens + ovis_out_tokens

            # Merge DotsOCR TABLE/FORM results into figure_texts (Ovis left those as markers only)
            figure_texts = list(ovis_result)
            for i, idx in enumerate(table_form_indices):
                figure_texts[idx] = f"FIGURE_TYPE: {figure_types[idx]}\nCONTENT:\n{dots_results[i]}"

            print(f"Figure OCR completed: {len(figure_texts)} figures processed")
            print(f"Token usage - Input: {input_tokens}, Output: {output_tokens}")

            # Merge results back into elements
            import re

            ovis_timing_info["batch_input_preparation"] = batch_prep_time
            ovis_timing_info["classification"] = t_classify_end - t_classify_start
            ovis_timing_info["phase2_concurrent"] = t_phase2_end - t_phase2_start
            ovis_timing_info["ovis_extraction"] = ovis_extract_elapsed
            ovis_timing_info["dots_figure_extraction"] = dots_extract_elapsed
            ovis_timing_info["num_table_form_figures"] = len(table_form_indices)
            ovis_timing_info["input_tokens"] = input_tokens
            ovis_timing_info["output_tokens"] = output_tokens
            ovis_timing_info["num_figures"] = len(figures_to_process)
            for idx, (element, text, cropped_img, meta) in enumerate(
                zip(figure_elements, figure_texts, figures_to_process, figure_metadata)
            ):
                # Parse FIGURE_TYPE from structured output if present
                is_barcode = False
                is_table = False
                is_form = False
                figure_type = None
                if "FIGURE_TYPE:" in text:
                    for line in text.split("\n"):
                        if line.startswith("FIGURE_TYPE:"):
                            figure_type = line.replace("FIGURE_TYPE:", "").strip()
                            is_barcode = figure_type == "BARCODE"
                            is_table = figure_type == "TABLE"
                            is_form = figure_type == "FORM"
                            break

                # Both TABLE and FORM were extracted with DOTSOCR_TABLE_PROMPT → HTML output
                uses_html = is_table or is_form

                # Extract clean content based on type
                clean_text = text
                if uses_html:
                    matches = re.findall(r"<table.*?</table>", text, re.DOTALL | re.IGNORECASE)
                    clean_text = "\n".join(matches) if matches else text

                # Store content in element
                if uses_html:
                    from markdownify import markdownify as md

                    markdown_text = md(clean_text, heading_style="ATX")

                    element.ocr_text = clean_text
                    element.html = clean_text
                    element.markdown = (
                        f"{element.markdown}\n\n{markdown_text}"
                        if element.markdown
                        else markdown_text
                    )
                    element.fragment_type = (
                        PageFragmentType.TABLE if is_table else PageFragmentType.FORM
                    )
                    print(
                        f"   ✓ Figure {idx} → {figure_type} (DotsOCR extraction, converted to markdown)"
                    )
                else:
                    element.ocr_text = clean_text
                    element.markdown = (
                        f"{element.markdown}\n\n{clean_text}" if element.markdown else clean_text
                    )

                if detect_barcode and is_barcode:
                    print(f"🔍 Figure {idx}: Ovis text = '{text[:100]}...'", flush=True)
                    # Change fragment type to BARCODE since our detection and classification are perfect
                    element.fragment_type = PageFragmentType.BARCODE

                    try:

                        from pyzbar.pyzbar import decode

                        # Use pre-collected padded crop (images_by_page was already freed)
                        padded_img = meta["padded_crop"] if meta["padded_crop"] else cropped_img

                        # Read barcode(s) from the image
                        results = decode(padded_img)
                        print(f"Decoded barcode: {results}")

                        if results:

                            decoded_text = f"{results[0].type}: {results[0].data.decode('utf-8', errors='replace')}"
                            print(f"✅ Decoded barcode: {decoded_text}")

                            # Update element with decoded barcode
                            element.ocr_text = decoded_text
                            element.markdown = decoded_text

                        else:
                            print("⚠️ Warning: Pyzbar barcode decoding failed, trying zxing")
                            # try zxing on the same barcode image
                            import zxing

                            reader = zxing.BarCodeReader()
                            result = reader.decode(padded_img)
                            print(f"Decoded barcode with zxing: {result}")
                            if result:
                                decoded_text = f"{result.format}: {result.parsed}"
                                print(f"✅ Decoded barcode with zxing: {decoded_text}")
                                element.ocr_text = decoded_text
                                element.markdown = decoded_text
                            else:
                                print("⚠️ Warning: ZXing barcode decoding failed")

                    except Exception as barcode_err:
                        print(f"⚠️ Warning: Barcode decoding failed: {barcode_err}")

                # Encode image as base64 if requested
                if include_image_in_output:
                    try:
                        from tensorlake_docai.pipeline.routing import pil_image_to_base64

                        element.image_base64 = pil_image_to_base64(cropped_img)
                        print(f"Encoded figure image as base64 ({len(element.image_base64)} bytes)")
                    except Exception as img_err:
                        print(f"⚠️ Warning: Failed to encode figure image: {img_err}")

        except Exception as e:
            print(f"⚠️ Warning: Ovis figure OCR failed, continuing without figure text: {e}")
            import traceback

            traceback.print_exc()
            ovis_timing_info = {"error": str(e)}
            # Don't raise - continue with layouts without figure OCR

            # Still encode images even if OCR failed, if requested
            if include_image_in_output:
                try:
                    from tensorlake_docai.pipeline.routing import pil_image_to_base64

                    for element, cropped_img in zip(figure_elements, figures_to_process):
                        element.image_base64 = pil_image_to_base64(cropped_img)
                    print(
                        f"Encoded {len(figure_elements)} figure images as base64 (OCR failed but images preserved)"
                    )
                except Exception as img_err:
                    print(f"⚠️ Warning: Failed to encode figure images: {img_err}")

        # Clean up large collections to free memory
        del figures_to_process, figure_elements, figure_metadata, batch_inputs
        return ovis_timing_info

    @modal.method()
    async def run_vllm_dots_inference_from_bytes(
        self,
        file_bytes: bytes,
        file_type: str,
        page_numbers: list[int] | None,
        sampling_params_dict,
        figure_ocr_prompt: str | None = None,
        debug_save_figures: bool = False,
        include_image_in_output: bool = False,
        detect_barcode: bool = False,
        key_value_extraction: bool = False,
        request_id: str | None = None,
    ):
        """
        Use SimplePageCreator for images/TIFF/PDF bytes to produce images and run inference.
        file_type: 'pdf' | 'jpg' | 'jpeg' | 'png' | 'tif' | 'tiff'
        figure_ocr_prompt: Optional custom prompt for figure OCR
        debug_save_figures: If True, save cropped figure images to debug volume
        include_image_in_output: If True, include base64-encoded image data for FIGURE elements
        detect_barcode: If True, decode barcodes identified by Ovis
        request_id: Optional request ID for logging
        """
        import time
        from datetime import datetime

        req_prefix = f"[Request ID: {request_id}] " if request_id else ""
        start_time = datetime.now().strftime("%H:%M:%S.%f")[:-3]
        print(f"{req_prefix}[{start_time}] Starting Modal DotsOCR SPC-bytes processing")

        try:
            import asyncio
            from vllm import SamplingParams

            timing_info = {}
            from tensorlake_docai.pipeline.simple_page_creator import (
                SimplePageCreator,
                ImageDimensions,
            )
            from tensorlake_docai.ocr.utils import create_page_layout_from_dotsocr_elements

            t_img_start = time.time()
            dims = ImageDimensions(
                min_pixels=PDF_RENDER_MIN_PIXELS,
                max_pixels=PDF_RENDER_MAX_PIXELS,
                target_dpi=PDF_RENDER_TARGET_DPI,
                upgrade_image_dpi=(file_type in ("jpg", "jpeg", "png", "tif", "tiff")),
            )
            spc = SimplePageCreator(
                scale_factor=PDF_RENDER_SCALE_FACTOR,
                batch_size=PDF_RENDER_BATCH_SIZE,
                memory_gb=None,
            )

            images_by_page = {}
            image_sizes = {}
            scale_factors = {}
            pdf_sizes = {}
            wanted = sorted(set(page_numbers or []))
            if file_type == "pdf":
                # Submit tasks to shared process pool (avoids GIL blocking)
                dims_dict = {
                    "min_pixels": dims.min_pixels,
                    "max_pixels": dims.max_pixels,
                    "target_dpi": dims.target_dpi,
                    "upgrade_image_dpi": dims.upgrade_image_dpi,
                }

                # Split pages into equal chunks across all thread pool workers.
                # consecutive_numbers() only splits at non-consecutive boundaries,
                # so a single 25-page request becomes one chunk on one thread.
                # Equal-size chunks give full parallelism across all workers.
                pages_list = wanted or [1]
                n = len(pages_list)
                chunk_size = max(
                    1,
                    (n + PDF_RENDER_PROCESS_POOL_SIZE - 1) // PDF_RENDER_PROCESS_POOL_SIZE,
                )

                # Use shared process pool via asyncio
                loop = asyncio.get_running_loop()
                tasks = []
                for i in range(0, n, chunk_size):
                    task = loop.run_in_executor(
                        self.render_executor,
                        render_pdf_pages_worker,
                        file_bytes,
                        pages_list[i : i + chunk_size],
                        dims_dict,
                    )
                    tasks.append(task)

                # Wait for all subranges to complete
                results_list = await asyncio.gather(*tasks)

                # Merge results from all subranges and deserialize images
                from PIL import Image as PILImage
                import io

                for subrange_results in results_list:
                    for p, data in subrange_results.items():
                        img = PILImage.open(io.BytesIO(data["img_bytes"]))
                        images_by_page[p] = img
                        image_sizes[p] = data["size"]
                        scale_factors[p] = data["scale_factor"]
                        pdf_sizes[p] = data["pdf_size"]
            elif file_type in ("tif", "tiff"):
                for batch in spc._iter_batches_tiff(file_bytes, wanted, dims):  # type: ignore[attr-defined]
                    for p, img in batch.page_images.items():
                        images_by_page[p] = img
                        image_sizes[p] = img.size
                        scale_factors[p] = batch.scale_factor
                        pdf_sizes[p] = batch.original_sizes.get(p, img.size)
            elif file_type in ("jpg", "jpeg", "png"):
                for batch in spc._iter_batches_image(file_bytes, dims):  # type: ignore[attr-defined]
                    img = next(iter(batch.page_images.values()))
                    images_by_page[1] = img
                    image_sizes[1] = img.size
                    scale_factors[1] = batch.scale_factor
                    pdf_sizes[1] = batch.original_sizes.get(1, img.size)

            else:
                raise RuntimeError(f"Unsupported file_type: {file_type}")

            t_img_end = time.time()
            timing_info["image_creation"] = t_img_end - t_img_start
            print(f"{req_prefix}Image creation took: {timing_info['image_creation']:.2f}s")
            sampling_params = SamplingParams(**sampling_params_dict)
            prompt_str = f"<|img|><|imgpad|><|endofimg|>{DOTSOCR_LAYOUT_PROMPT}"
            messages = [{"role": "user", "content": prompt_str}]
            formatted_prompt = self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            ordered_pages = wanted or list(sorted(images_by_page.keys()))
            ordered_page_items = [
                (p, images_by_page[p]) for p in ordered_pages if p in images_by_page
            ]

            t0 = time.time()
            # Process all pages asynchronously using AsyncLLM
            # Create separate async generators for each page

            # Collect per-page timing stats; safe to append from concurrent coroutines
            # because asyncio runs on a single event loop thread.
            page_stats_list: list[dict] = []

            async def process_page(page_idx: int, img, page_num: int):
                """Process a single page and return the layout"""
                from vllm.v1.engine.exceptions import EngineDeadError

                try:
                    # Use unique request ID by including current time or random UUID to avoid collisions
                    import uuid

                    request_id = f"dots_ocr_page_{page_num}_{page_idx}_{uuid.uuid4().hex[:8]}"

                    pdf_size = pdf_sizes.get(page_num, img.size)
                    print(
                        f"📄 Page {page_num}: rendered={img.size[0]}x{img.size[1]}px, pdf_size={int(pdf_size[0])}x{int(pdf_size[1])}, scale={img.size[0]/pdf_size[0]:.2f}x"
                    )

                    # Run generation with repetition detection
                    result_text, stopped_early, gen_stats = (
                        await self._generate_with_repetition_detection(
                            img,
                            formatted_prompt,
                            sampling_params,
                            request_id,
                            context=f"Page {page_num}",
                        )
                    )
                    page_stats_list.append({"page": page_num, **gen_stats})

                    # Handle early stopping with cropping and re-inference
                    if stopped_early:
                        merged_layout = await self._attempt_recovery_with_crop(
                            result_text,
                            img,
                            page_num,
                            request_id,
                            formatted_prompt,
                            sampling_params,
                            pdf_sizes,
                        )
                        if merged_layout:
                            return merged_layout
                        # If recovery failed, fall through to create layout from partial results

                    # Create layout from the result (normal path or fallback)
                    layout = create_page_layout_from_dotsocr_elements(
                        page_num=page_num,
                        dotsocr_elements=result_text,
                        image_size=(img.size[0], img.size[1]),
                        pdf_size=pdf_sizes.get(page_num, (img.size[0], img.size[1])),
                    )
                    return layout
                except EngineDeadError:
                    print(
                        f"🔴 FATAL: EngineDeadError on page {page_num} - forcing container restart"
                    )
                    import traceback

                    traceback.print_exc()
                    os._exit(1)  # Force Modal to restart container

                except Exception as page_err:
                    # Isolate single-page failures so the rest of the batch still succeeds.
                    # EngineDeadError is re-raised above; everything else (timeouts, parse
                    # errors, OOM) returns an empty layout rather than aborting all pages.
                    import traceback

                    print(f"⚠️ Page {page_num} failed, returning empty layout: {page_err}")
                    traceback.print_exc()
                    from tensorlake_docai.models.layout_objects import PageLayout

                    pdf_size = pdf_sizes.get(page_num, (0, 0))
                    return PageLayout(
                        elements=[],
                        shape=(int(pdf_size[0]), int(pdf_size[1])),
                        page_number=page_num,
                        page_dimensions={
                            "width": int(pdf_size[0]),
                            "height": int(pdf_size[1]),
                        },
                    )

            # Process all pages concurrently
            tasks = [
                process_page(idx, img, page_num)
                for idx, (page_num, img) in enumerate(ordered_page_items)
            ]
            layouts = await asyncio.gather(*tasks)

            dt = time.time() - t0
            end_time = datetime.now().strftime("%H:%M:%S.%f")[:-3]
            timing_info["dots_ocr_inference"] = dt
            timing_info["num_pages_for_dots_ocr"] = len(ordered_page_items)
            timing_info["per_page_stats"] = sorted(page_stats_list, key=lambda s: s["page"])

            # System-level throughput: total output tokens across all pages divided by
            # the wall-clock batch time (not the sum of per-page times, since pages ran
            # concurrently — summing would inflate the denominator and undercount tok/s).
            total_output_tokens = sum(s.get("output_tokens", 0) for s in page_stats_list)
            system_tok_per_s = total_output_tokens / dt if dt > 0 else 0.0
            timing_info["system_tok_per_s"] = round(system_tok_per_s, 0)
            timing_info["total_output_tokens"] = total_output_tokens

            print(
                f"{req_prefix}[{end_time}] Modal DotsOCR SPC-bytes timer: {timing_info['dots_ocr_inference']:.2f}s for {len(ordered_page_items)} pages"
            )
            print(
                f"{req_prefix}DotsOCR inference took: {timing_info['dots_ocr_inference']:.2f}s for {len(ordered_page_items)} pages, system throughput: {system_tok_per_s:.0f} tok/s ({total_output_tokens} total output tokens)"
            )

            # Clean up large image collections no longer needed
            del ordered_page_items, image_sizes, scale_factors

            # Process figures: collect all figures from all pages and call Ovis
            t_ovis_start = time.time()
            ovis_detailed_timing = await self._process_figures_with_ovis(
                layouts,
                images_by_page,
                figure_ocr_prompt,
                debug_save_figures,
                include_image_in_output,
                detect_barcode,
                key_value_extraction,
                request_id,
            )
            t_ovis_end = time.time()
            total_ovis_time = t_ovis_end - t_ovis_start
            timing_info["ovis_figure_processing"] = total_ovis_time
            timing_info["ovis_detailed"] = ovis_detailed_timing
            print(
                f"{req_prefix}Ovis figure processing took: {timing_info['ovis_figure_processing']:.2f}s"
            )

            # Free the full-resolution page image cache — each page image can be
            # tens of MB; for large documents this collection holds most of the
            # container's working memory and is no longer needed after figure OCR.
            del images_by_page

            return layouts, timing_info
        except Exception as e:
            import traceback

            traceback.print_exc()
            error_time = datetime.now().strftime("%H:%M:%S.%f")[:-3]
            raise RuntimeError(f"{req_prefix}[{error_time}] error processing bytes: {e}")


@app.cls(
    image=image,
    gpu="H100",
    timeout=30 * 60,
    retries=2,
    # max_containers=3,
    cpu=2.0,
    min_containers=1,  # Keep at least 1 container warm to avoid cold starts
    memory=16384,  # 16 GB is sufficient for Ovis 9B model (reduced from 32GB)
    scaledown_window=120,  # Match DotsOCR's window for consistency
)
@modal.concurrent(
    max_inputs=OVIS_MAX_CONCURRENT_REQUESTS, target_inputs=OVIS_TARGET_CONCURRENT_REQUESTS
)
class OvisInference:
    """
    Modal class for Ovis inference with model caching.

    The model is loaded once per container using @enter, and then reused
    for multiple inference calls, dramatically reducing overhead.
    """

    @modal.enter()
    def load_model(self):
        # ---- FORCE CUDA INIT (vLLM 0.12+ Modal fix) ----
        import torch

        assert torch.cuda.is_available(), "CUDA not available in Modal container"
        torch.cuda.set_device(0)
        torch.cuda.init()
        torch.cuda.synchronize()
        print("✅ CUDA initialized early for vLLM")
        # -----------------------------------------------
        """Load ONE async vLLM engine that handles all requests"""
        from vllm import SamplingParams
        from vllm import AsyncEngineArgs, AsyncLLMEngine
        from vllm.sampling_params import StructuredOutputsParams
        from transformers import AutoTokenizer

        print("🚀 Loading Ovis model in Modal container (one-time initialization)...")

        self.model_dir = OVIS_MODEL_DIR

        # Load tokenizer first
        print(f"Loading tokenizer from: {self.model_dir}")
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_dir, trust_remote_code=True)

        # Initialize the async engine (this is the expensive operation we want to cache)
        print(f"Initializing Ovis AsyncLLM from: {self.model_dir}")
        engine_args = AsyncEngineArgs(
            model=self.model_dir,
            max_model_len=8192,
            dtype="bfloat16",
            max_num_batched_tokens=8192,
            max_num_seqs=48,
            trust_remote_code=True,
            # disable_mm_preprocessor_cache=False,
            enable_chunked_prefill=True,
            limit_mm_per_prompt={"image": 1, "video": 0},
            gpu_memory_utilization=0.85,
            # tensor_parallel_size=2,
        )
        self.llm = AsyncLLMEngine.from_engine_args(engine_args)

        # Sampling params for classification with structured outputs (vLLM 0.13.0+)
        structured_outputs_params = StructuredOutputsParams(
            choice=["BARCODE", "CHART", "DIAGRAM", "FORM", "TABLE", "OTHER"]
        )
        self.classification_sampling_params = SamplingParams(
            temperature=0.0, max_tokens=20, structured_outputs=structured_outputs_params
        )

        # Regular sampling params for general figure OCR (CHART, FORM, TABLE)
        self.figure_sampling_params = SamplingParams(
            temperature=0.0, top_p=1.0, top_k=0, max_tokens=4096, repetition_penalty=1.1
        )

        # Stricter sampling params for DIAGRAM to prevent repetition hallucination
        self.diagram_sampling_params = SamplingParams(
            temperature=0.0, top_p=1.0, top_k=0, max_tokens=2048, repetition_penalty=1.2
        )

        # Compact sampling params for OTHER (captions/simple figures)
        self.caption_sampling_params = SamplingParams(
            temperature=0.0, top_p=1.0, top_k=0, max_tokens=512, repetition_penalty=1.1
        )

        # Summarization prompt for figures (Ovis2.5 manual format - apply_chat_template causes vLLM multimodal issues)
        # Adding empty <think></think> tags to disable thinking mode (equivalent to enable_thinking=False)
        self.figure_ocr_prompt_template = "<|im_start|>user\n\n<image>\n{user_prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"

        print(
            "✅ Ovis AsyncLLM engine loaded and cached in Modal container - ready for concurrent async requests"
        )

    async def _run_inference(
        self, prompt: str, input_dict: dict, request_id: str, sampling_params=None
    ):
        """
        Helper method to run a single inference request.

        Args:
            prompt: User prompt text
            input_dict: Dict with multi_modal_data (image)
            request_id: Unique request ID
            sampling_params: Optional SamplingParams (defaults to self.figure_sampling_params)

        Returns:
            Tuple of (result_text, prompt_token_count, output_token_count)
        """
        import asyncio
        from vllm.v1.engine.exceptions import EngineDeadError

        if sampling_params is None:
            sampling_params = self.figure_sampling_params

        result_text = ""
        prompt_token_count = 0
        output_token_count = 0

        formatted_prompt = self.figure_ocr_prompt_template.replace("{user_prompt}", prompt)

        try:
            gen = self.llm.generate(
                prompt={
                    "prompt": formatted_prompt,
                    "multi_modal_data": input_dict["multi_modal_data"],
                },
                sampling_params=sampling_params,
                request_id=request_id,
            )

            try:
                async with asyncio.timeout(240):
                    async for output in gen:
                        if output.finished:
                            result_text = output.outputs[0].text
                            prompt_token_count = len(output.prompt_token_ids)
                            output_token_count = len(output.outputs[0].token_ids)
            finally:
                await gen.aclose()
        except EngineDeadError:
            print(
                f"🔴 FATAL: Ovis EngineDeadError on request {request_id} - forcing container restart"
            )
            import traceback

            traceback.print_exc()
            os._exit(1)  # Force Modal to restart container

        return result_text, prompt_token_count, output_token_count

    async def _classify_figures(self, batch_inputs, req_prefix=""):
        """
        Classify all figures into types: BARCODE, CHART, DIAGRAM, FORM, TABLE, OTHER
        Uses GuidedDecodingParams with choice constraint for guaranteed valid output.

        Args:
            batch_inputs: List of prepared inputs for vLLM with cropped figure images
            req_prefix: Optional request ID prefix for logging

        Returns:
            List of tuples: (index, figure_type, input_tokens, output_tokens)
        """
        import asyncio
        import uuid

        print(
            f"{req_prefix}📋 Step 1: Classifying {len(batch_inputs)} figures with guided decoding..."
        )

        async def classify_one(idx: int, input_dict: dict):
            request_id = f"classify_{idx}_{uuid.uuid4().hex[:8]}"
            result, in_tokens, out_tokens = await self._run_inference(
                FIGURE_CLASSIFICATION_PROMPT,
                input_dict,
                request_id,
                sampling_params=self.classification_sampling_params,  # Use guided choice
            )
            # Result is already constrained to valid choices
            figure_type = result.strip()
            return idx, figure_type, in_tokens, out_tokens

        tasks = [classify_one(idx, inp) for idx, inp in enumerate(batch_inputs)]
        return await asyncio.gather(*tasks)

    @modal.method()
    async def run_vllm_ovis_classify_only(self, batch_inputs, request_id: str | None = None):
        """Classify all figures and return types without running extraction."""
        req_prefix = f"[Request ID: {request_id}] " if request_id else ""
        classifications = await self._classify_figures(batch_inputs, req_prefix)
        figure_types = {}
        total_input_tokens = 0
        total_output_tokens = 0
        for idx, figure_type, in_tok, out_tok in classifications:
            figure_types[idx] = figure_type
            total_input_tokens += in_tok
            total_output_tokens += out_tok
        return figure_types, total_input_tokens, total_output_tokens

    @modal.method()
    async def run_vllm_ovis_figure_ocr(
        self,
        batch_inputs,
        figure_types: dict,
        request_id: str | None = None,
        key_value_extraction: bool = False,
        figure_ocr_prompt: str | None = None,
        skip_types: list[str] | None = None,
    ):
        """
        Extract content for classified figures using Ovis.

        Classification must be done first via run_vllm_ovis_classify_only.
        Types in skip_types are returned as classification markers only —
        the caller (DotsOCRInference) handles their extraction externally.

        Args:
            batch_inputs: List of prepared inputs for vLLM with cropped figure images
            figure_types: Dict mapping figure index → type (from run_vllm_ovis_classify_only)
            request_id: Optional request ID for logging and tracing
            key_value_extraction: If True, skip FORM extraction (handled upstream)
            figure_ocr_prompt: Optional custom prompt for OTHER type
            skip_types: Types to skip — return classification marker only (e.g. ["TABLE", "FORM"])

        Returns:
            Tuple of (results, input_tokens, output_tokens, timing_info)
        """
        import time
        import asyncio
        import uuid

        req_prefix = f"[Request ID: {request_id}] " if request_id else ""
        print(
            f"{req_prefix}Ovis extraction: {len(batch_inputs)} figures, skipping {skip_types or []}"
        )

        prompt_map = {
            "CHART": FIGURE_CHART_EXTRACTION_PROMPT,
            "DIAGRAM": FIGURE_DIAGRAM_EXTRACTION_PROMPT,
            "FORM": FIGURE_FORM_EXTRACTION_PROMPT,
            "TABLE": FIGURE_TABLE_EXTRACTION_PROMPT,
            "OTHER": figure_ocr_prompt if figure_ocr_prompt else FIGURE_CAPTION_PROMPT,
        }
        params_map = {
            "DIAGRAM": self.diagram_sampling_params,
            "OTHER": self.caption_sampling_params,
        }

        async def process_single_figure(idx: int, figure_type: str):
            if figure_type == "BARCODE":
                return idx, "FIGURE_TYPE: BARCODE", 0, 0
            if skip_types and figure_type in skip_types:
                return idx, f"FIGURE_TYPE: {figure_type}", 0, 0
            if figure_type == "FORM" and key_value_extraction:
                return idx, "", 0, 0
            prompt = prompt_map.get(figure_type, FIGURE_CAPTION_PROMPT)
            sampling_params = params_map.get(figure_type, None)
            inference_request_id = f"{figure_type.lower()}_{idx}_{uuid.uuid4().hex[:8]}"
            text, in_tok, out_tok = await self._run_inference(
                prompt, batch_inputs[idx], inference_request_id, sampling_params
            )
            return idx, f"FIGURE_TYPE: {figure_type}\nCONTENT:\n{text}", in_tok, out_tok

        t_start = time.time()
        tasks = [process_single_figure(idx, figure_types[idx]) for idx in range(len(batch_inputs))]
        figure_results = await asyncio.gather(*tasks)
        t_end = time.time()

        results = [None] * len(batch_inputs)
        total_input_tokens = 0
        total_output_tokens = 0
        for idx, text, in_tok, out_tok in figure_results:
            results[idx] = text
            total_input_tokens += in_tok
            total_output_tokens += out_tok

        timing_info = {}
        print(
            f"{req_prefix}Ovis extraction done: {t_end - t_start:.2f}s, tokens in={total_input_tokens} out={total_output_tokens}"
        )
        return results, total_input_tokens, total_output_tokens, timing_info
