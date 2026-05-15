# SPDX-License-Identifier: Apache-2.0
import os
from typing import OrderedDict as TypingOrderedDict, Dict, Any, List, Tuple, Optional

from collections import OrderedDict

from tensorlake.applications import RequestError as RequestException
from tensorlake_docai.pipeline.routing import is_model_downloaded, download_model

# Model locations
STRIKETHROUGH_DETECTOR_MODEL_NAME = "04_29"
STRIKETHROUGH_DETECTOR_MODEL_DIR_S3 = f"strikethrough_detection/{STRIKETHROUGH_DETECTOR_MODEL_NAME}"
STRIKETHROUGH_DETECTOR_MODEL_PATH = os.path.join(
    os.path.expanduser("~/.cache/documentaimodels/strikethrough_detection"),
    STRIKETHROUGH_DETECTOR_MODEL_NAME,
)


_STRIKE_MODEL = None
_STRIKE_PROCESSOR = None


def _configure_cpu_runtime() -> None:
    """Tune PyTorch CPU runtime for better throughput on inference."""
    try:
        import torch

        num_threads = max(1, (os.cpu_count() or 4) - 1)
        torch.set_num_threads(num_threads)
        torch.set_num_interop_threads(min(4, max(1, num_threads // 2)))
        if hasattr(torch.backends, "mkldnn"):
            torch.backends.mkldnn.enabled = True
        try:
            torch.set_float32_matmul_precision("high")
        except Exception:
            pass
    except Exception as e:
        print(f"CPU runtime tuning skipped: {e}")


def _ensure_model_on_disk() -> None:
    try:
        if not is_model_downloaded(STRIKETHROUGH_DETECTOR_MODEL_PATH):
            download_model(STRIKETHROUGH_DETECTOR_MODEL_PATH, STRIKETHROUGH_DETECTOR_MODEL_DIR_S3)
    except Exception as e:
        print(f"Strikethrough model download failed: {e}")
        raise RequestException(
            message="Strikethrough model download failed. Please contact TensorLake support with the trace ID of the job."
        )


def _get_model_and_processor():
    global _STRIKE_MODEL, _STRIKE_PROCESSOR
    if _STRIKE_MODEL is not None and _STRIKE_PROCESSOR is not None:
        return _STRIKE_MODEL, _STRIKE_PROCESSOR

    _ensure_model_on_disk()
    _configure_cpu_runtime()

    try:
        from transformers import AutoImageProcessor, AutoModelForObjectDetection

        _STRIKE_PROCESSOR = AutoImageProcessor.from_pretrained(
            STRIKETHROUGH_DETECTOR_MODEL_PATH, local_files_only=True
        )
        _STRIKE_MODEL = (
            AutoModelForObjectDetection.from_pretrained(
                STRIKETHROUGH_DETECTOR_MODEL_PATH, local_files_only=True
            )
            .to("cpu")
            .eval()
        )
        return _STRIKE_MODEL, _STRIKE_PROCESSOR
    except Exception as e:
        print(f"Error loading strikethrough model: {e}")
        raise RequestException(
            message="Error loading strikethrough model. Please contact TensorLake support with the trace ID of the job."
        )


def _resize_2x(image):
    from PIL import Image

    return image.resize((image.width * 2, image.height * 2), resample=Image.LANCZOS)


def _resize_factor(image, factor: float):
    from PIL import Image

    if factor == 1.0:
        return image
    new_w = max(1, int(image.width * factor))
    new_h = max(1, int(image.height * factor))
    return image.resize((new_w, new_h), resample=Image.LANCZOS)


def _white_out_boxes(
    image,
    boxes: List[List[float]],
    bbox_padding: int = 4,
):
    from PIL import ImageDraw

    width, height = image.size
    draw = ImageDraw.Draw(image)
    for box in boxes:
        try:
            x1, y1, x2, y2 = map(int, box)
        except Exception:
            # Skip malformed boxes
            continue
        x1_pad = max(x1 - bbox_padding, 0)
        y1_pad = max(y1 - bbox_padding, 0)
        x2_pad = min(x2 + bbox_padding, width)
        y2_pad = min(y2 + bbox_padding, height)
        draw.rectangle([(x1_pad, y1_pad), (x2_pad, y2_pad)], fill=255)
    return image


def clean_page_images(
    page_images: TypingOrderedDict[int, Any],
    upsample_for_detection: bool = False,
    detection_downscale_factor: float = 1.0,
    bbox_padding: int = 1,
    debug_dir: str | None = None,
    debug_format: str = "PNG",
) -> TypingOrderedDict[int, Any]:
    """
    CPU-only strikethrough removal for a set of page images.

    Strategy:
    - Create 2x resized copies for detection to match the reference scaling logic
    - Run detector on 2x images (process_strikethrough_and_char_detection scales boxes by 0.5)
    - White-out the resulting boxes on the original-scale images
    """
    if not page_images:
        return page_images

    # Build inputs for detection
    # If upsample_for_detection is True, use 2x images to align with adaptive module's internal 0.5 box scaling.
    # If False, use images as-is and compensate by scaling boxes x2 after detection.
    detection_inputs: List[Any] = []
    page_numbers: List[int] = []
    # Prepare debug directory if requested
    if debug_dir:
        try:
            os.makedirs(debug_dir, exist_ok=True)
        except Exception as e:
            print(f"Failed to create debug directory '{debug_dir}': {e}")

    for page_number, img in page_images.items():
        page_numbers.append(page_number)
        det_img = _resize_2x(img) if upsample_for_detection else img
        det_img = _resize_factor(det_img, detection_downscale_factor)
        detection_inputs.append(det_img)
        # Save BEFORE image if debug enabled
        if debug_dir:
            try:
                img.save(
                    os.path.join(
                        debug_dir, f"page_{page_number:04d}_before.{debug_format.lower()}"
                    ),
                    format=debug_format,
                )
            except Exception as e:
                print(f"Debug save (before) failed for page {page_number}: {e}")

    # Try Modal first, fallback to CPU if needed
    use_modal = True
    modal_error = None

    try:
        # Lazy import to avoid module import errors when not used
        from tensorlake_docai.ocr.adaptive_threshold_stage import call_adaptive_threshold_stage
        import time

        print("🚀 Using Modal GPU for strikethrough detection")
        modal_start = time.time()
        strike_results = call_adaptive_threshold_stage(detection_inputs)
        modal_end = time.time()
        print(f"✅ Modal GPU processing completed in {modal_end - modal_start:.2f}s")

    except Exception as e:
        modal_error = str(e)
        print(f"⚠️  Modal GPU failed: {e}")

        # Check if CPU fallback is available
        try:
            # Try CPU fallback
            print("🔄 Attempting CPU fallback for strikethrough detection")
            use_modal = False

            # Get CPU model and processor
            cpu_model, cpu_processor = _get_model_and_processor()

            # Process with CPU
            from tensorlake_docai.ocr.adaptive_threshold_stage import (
                process_strikethrough_and_char_detection,
            )

            cpu_start = time.time()
            strike_results = []

            # Process in batches for CPU
            batch_size = 5  # Smaller batch for CPU
            for i in range(0, len(detection_inputs), batch_size):
                batch = detection_inputs[i : i + batch_size]
                batch_results = process_strikethrough_and_char_detection(
                    batch, cpu_model, cpu_processor
                )
                strike_results.extend(batch_results)

            cpu_end = time.time()
            print(f"✅ CPU processing completed in {cpu_end - cpu_start:.2f}s")

        except Exception as cpu_e:
            # Both Modal and CPU failed
            print(f"❌ CPU fallback also failed: {cpu_e}")
            print(f"Original Modal error: {modal_error}")
            raise RequestException(
                message="Strikethrough detection failed. Please try again or contact support with the trace ID of the job."
            )

    # Apply white-out boxes to original-scale images
    cleaned: TypingOrderedDict[int, Any] = OrderedDict()
    for page_number, result in zip(page_numbers, strike_results):
        boxes = result.get("boxes") or []
        # Compensate for adaptive module's internal 0.5 box scaling if we did not upsample inputs
        scale = 1.0
        if not upsample_for_detection:
            scale *= 2.0
        if detection_downscale_factor != 1.0:
            # If we downscaled inputs for detection, scale boxes back up
            scale *= 1.0 / max(detection_downscale_factor, 1e-6)
        if boxes and scale != 1.0:
            boxes = [[b[0] * scale, b[1] * scale, b[2] * scale, b[3] * scale] for b in boxes]
        cleaned_img = _white_out_boxes(
            page_images[page_number],
            boxes,
            bbox_padding=bbox_padding,
        )
        cleaned[page_number] = cleaned_img
        # Save AFTER image if debug enabled
        if debug_dir:
            try:
                cleaned_img.save(
                    os.path.join(debug_dir, f"page_{page_number:04d}_after.{debug_format.lower()}"),
                    format=debug_format,
                )
            except Exception as e:
                print(f"Debug save (after) failed for page {page_number}: {e}")

    # Print summary
    total_boxes = sum(len(result.get("boxes", [])) for result in strike_results)
    print("")
    print("📊 Strikethrough Detection Summary:")
    print(f"   ├─ Method: {'Modal GPU' if use_modal else 'CPU Fallback'}")
    print(f"   ├─ Pages processed: {len(cleaned)}")
    print(f"   ├─ Total strikethroughs found: {total_boxes}")
    print(f"   └─ Avg strikethroughs per page: {total_boxes/len(cleaned):.1f}")

    return cleaned


def build_multipage_tiff_bytes(
    page_images: TypingOrderedDict[int, Any],
    compression: str = "tiff_lzw",
    dpi: int = 72,
) -> bytes:
    """
    Build a multi-page TIFF (in-memory) from PIL images ordered by page number.

    Args:
        page_images: OrderedDict of {page_number: PIL.Image}
        compression: TIFF compression ('tiff_lzw' recommended)
        dpi: Resolution to embed. Use 72 to align with Azure extractor pixel conversion.

    Returns:
        bytes of the multi-page TIFF
    """
    import io

    if not page_images:
        raise RequestException(
            message="No pages found for strikethrough detection, please check your input."
        )

    # Ensure deterministic order
    sorted_items: List[Tuple[int, Any]] = sorted(page_images.items(), key=lambda x: x[0])
    first_page_num, first_img = sorted_items[0]

    # Convert images to RGB to avoid palette/grayscale issues
    first_rgb = first_img.convert("RGB")
    rest_rgb = [img.convert("RGB") for _, img in sorted_items[1:]]

    buffer = io.BytesIO()
    first_rgb.save(
        buffer,
        format="TIFF",
        save_all=True,
        append_images=rest_rgb,
        compression=compression,
        dpi=(dpi, dpi),
    )
    return buffer.getvalue()


def build_multipage_pdf_bytes(
    page_images: TypingOrderedDict[int, Any],
    scale_factor: Optional[int] = None,
    compression_quality: Optional[int] = 85,
) -> bytes:
    import io
    import img2pdf

    dpi = int(72 * scale_factor) if scale_factor and scale_factor > 1 else 72

    image_bytes_list = []
    for _, img in page_images.items():
        if img.mode != "RGB":
            img = img.convert("RGB")
        buffer = io.BytesIO()
        img.save(buffer, format="JPEG", quality=compression_quality, optimize=True)
        image_bytes_list.append(buffer.getvalue())

    first_img = next(iter(page_images.values()))
    width_pt = first_img.width * 72.0 / dpi
    height_pt = first_img.height * 72.0 / dpi

    layout_fun = img2pdf.get_layout_fun((width_pt, height_pt))
    return img2pdf.convert(image_bytes_list, layout_fun=layout_fun, dpi=dpi)


def debug_log_cleaned_pdf_size(saved_path: str, parse_result: Any) -> None:
    """Print debug info comparing final cleaned PDF size vs original input size."""
    try:
        new_size = os.path.getsize(saved_path)
    except Exception:
        new_size = 0
    try:
        orig_bytes = parse_result.request.file_bytes
        if isinstance(orig_bytes, str):
            orig_bytes = orig_bytes.encode("utf-8")
        orig_size = len(orig_bytes or b"")
    except Exception:
        orig_size = 0
    try:
        ratio = (float(new_size) / max(1, orig_size)) if orig_size else 0.0
        print(
            f"[StrikePre] final PDF {new_size} bytes ({new_size/1024/1024:.2f} MB) vs original {orig_size} bytes ({orig_size/1024/1024:.2f} MB), ratio={ratio:.2f}x; path={saved_path}"
        )
    except Exception as e:
        print(f"[StrikePre] size debug failed: {e}")


def build_cleaned_pdf_for_request(
    parse_result: Any,
    scale_factor: int = 4,
    jpeg_quality: int = 80,
    batch_size: int = 5,
    final_pdf_dpi: int = 144,
) -> Tuple[bytes, Dict[int, int], int]:
    import tempfile
    import shutil
    import tempfile as _tempfile
    from pathlib import Path
    from PIL import Image
    import img2pdf
    from tensorlake_docai.pipeline.simple_page_creator import SimplePageCreator

    spc = SimplePageCreator(scale_factor=scale_factor, batch_size=batch_size)

    temp_dir = tempfile.mkdtemp(prefix="spc_cleaned_")
    image_file_paths: List[str] = []
    seen_pages: List[int] = []

    try:
        for batch in spc.get_images_generator(parse_result):
            cleaned = clean_page_images(batch.page_images)
            for p in sorted(cleaned.keys()):
                img = cleaned[p]
                path = os.path.join(temp_dir, f"page_{int(p):06d}.jpg")
                if img.mode != "RGB":
                    img = img.convert("RGB")
                img.save(
                    path,
                    format="JPEG",
                    quality=jpeg_quality,
                    optimize=True,
                    subsampling=2,
                    progressive=True,
                )
                image_file_paths.append(path)
                seen_pages.append(int(p))
            cleaned.clear()

        ordered_original_pages = sorted(set(seen_pages))
        renumber_map: Dict[int, int] = {i + 1: p for i, p in enumerate(ordered_original_pages)}

        # Stream final PDF to disk to minimize memory
        with _tempfile.NamedTemporaryFile(
            prefix="cleaned_", suffix=".pdf", delete=False
        ) as _tmp_pdf:
            saved_path = _tmp_pdf.name
        dpi_val = max(72, int(final_pdf_dpi))

        with Image.open(image_file_paths[0]) as im:
            width_pt = im.width * 72.0 / max(1, dpi_val)
            height_pt = im.height * 72.0 / max(1, dpi_val)
        layout_fun = img2pdf.get_layout_fun((width_pt, height_pt))

        with open(saved_path, "wb") as fh:
            img2pdf.convert(image_file_paths, layout_fun=layout_fun, dpi=dpi_val, outputstream=fh)

        try:
            debug_log_cleaned_pdf_size(saved_path, parse_result)
        except Exception:
            pass

        pdf_bytes = Path(saved_path).read_bytes()
        return pdf_bytes, renumber_map, len(image_file_paths)

    finally:
        try:
            shutil.rmtree(temp_dir, ignore_errors=True)
        except Exception:
            pass
