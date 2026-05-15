# SPDX-License-Identifier: Apache-2.0
"""
Efficient implementation of adaptive_threhsold.py. Delete the other file if required.
"""

import os
from typing import Optional

import modal

from tensorlake_docai.preprocess.strikethrough import (
    STRIKETHROUGH_DETECTOR_HF_REPO,
    STRIKETHROUGH_DETECTOR_REVISION,
)

# Inlined from tensorlake_docai.ocr.utils so the Modal image's module-import
# step doesn't transitively pull in pipeline/routing.py and its heavy deps
# (boto3, pymupdf, pandas, etc.). Keep these two definitions in sync with
# utils.py.
STRIKETHROUGH_APP_NAME = os.environ.get("STRIKETHROUGH_APP_NAME") or "strikethrough_detector"


def modal_environment_name() -> Optional[str]:
    return os.environ.get("MODAL_ENVIRONMENT") or None


# Set PyTorch CUDA memory allocation configuration
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"


def get_class(boxes, labels, scores, class_id=16, confidence_threshold=0.1):
    import torch

    selected_indices = torch.nonzero(
        (labels == class_id) & (scores > confidence_threshold), as_tuple=True
    )[0].tolist()
    boxes_text = boxes[selected_indices]
    scores_text = scores[selected_indices]
    labels_text = labels[selected_indices]
    return boxes_text, scores_text, labels_text


def filter_overlapping(boxes, scores, labels, iou_threshold=0.5):
    from torchvision.ops import nms

    if boxes.numel() == 0:
        return boxes, scores, labels

    keep_indices = nms(boxes, scores, iou_threshold)

    return boxes[keep_indices], scores[keep_indices], labels[keep_indices]


def remove_class_regions(
    boxes_table,
    scores_table,
    labels_table,
    boxes,
    labels,
    scores,
    iou_threshold=0.01,
    nms_threshold=0.5,
):
    from torchvision.ops import box_iou
    import torch

    if boxes_table.numel() > 0:
        ious = box_iou(boxes, boxes_table)
        max_ious, _ = torch.max(ious, dim=1)
        keep_mask = max_ious < iou_threshold
        boxes, scores, labels = boxes[keep_mask], scores[keep_mask], labels[keep_mask]

    return boxes, labels, scores


def get_class_nms(boxes, labels, scores, confidence_threshold=0.1, iou_thr=0.001):
    import torch
    from torchvision.ops import nms

    class_id_mask = (labels != 0) & (labels != 1) & (labels != 2) & (labels != 4)
    valid_mask = class_id_mask & (scores > confidence_threshold)

    selected_indices = torch.nonzero(valid_mask, as_tuple=True)[0]
    boxes_filtered = boxes[selected_indices]
    scores_filtered = scores[selected_indices]
    labels_filtered = labels[selected_indices]

    if len(boxes_filtered) > 0:
        keep_indices = nms(boxes_filtered, scores_filtered, iou_thr)
        boxes_filtered = boxes_filtered[keep_indices]
        scores_filtered = scores_filtered[keep_indices]
        labels_filtered = labels_filtered[keep_indices]

    return boxes_filtered, labels_filtered, scores_filtered


def filter_overlapping_big_bbox(boxes, scores, labels, iou_threshold=0.00001):
    import torch
    from torchvision.ops import box_iou

    if boxes.size(0) <= 1:
        return boxes, scores, labels

    # Compute areas once
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])

    # Sort boxes by area (descending)
    sorted_indices = torch.argsort(areas, descending=True)
    boxes = boxes[sorted_indices]
    scores = scores[sorted_indices]
    labels = labels[sorted_indices]

    keep_mask = torch.ones(len(boxes), dtype=torch.bool, device=boxes.device)

    # Only compute upper triangle IOU for speed
    iou_matrix = box_iou(boxes, boxes)

    for i in range(len(boxes)):
        if not keep_mask[i]:
            continue
        # Get overlaps with all following boxes
        overlaps = iou_matrix[i, i + 1 :]
        overlap_indices = torch.where(overlaps > iou_threshold)[0] + (i + 1)

        # Remove smaller (already-sorted) boxes that overlap with this one
        keep_mask[overlap_indices] = False

    # Apply final mask
    boxes = boxes[keep_mask]
    scores = scores[keep_mask]
    labels = labels[keep_mask]

    return boxes, scores, labels


def remove_header_if_overlap_with_text(
    boxes_header, scores_header, labels_header, boxes_text, iou_threshold=0.1
):
    import torch

    if boxes_header.numel() == 0 or boxes_text.numel() == 0:
        return boxes_header, scores_header, labels_header

    # Compute areas
    area1 = (boxes_header[:, 2] - boxes_header[:, 0]) * (boxes_header[:, 3] - boxes_header[:, 1])
    area2 = (boxes_text[:, 2] - boxes_text[:, 0]) * (boxes_text[:, 3] - boxes_text[:, 1])

    # Compute intersection
    lt = torch.max(boxes_header[:, None, :2], boxes_text[:, :2])
    rb = torch.min(boxes_header[:, None, 2:], boxes_text[:, 2:])
    wh = (rb - lt).clamp(min=0)
    inter = wh[:, :, 0] * wh[:, :, 1]

    # Compute IoU
    union = area1[:, None] + area2 - inter
    iou = inter / union.clamp(min=1e-6)

    # Keep headers that do NOT overlap with any text box above threshold
    keep_mask = (iou <= iou_threshold).all(dim=1)

    return boxes_header[keep_mask], scores_header[keep_mask], labels_header[keep_mask]


def adaptive_nms_stage1(output):
    import torch

    labels = output["labels"]
    boxes = output["boxes"]
    scores = output["scores"]

    # RegionKV
    boxes_RegionKV, scores_RegionKV, labels_RegionKV = get_class(
        boxes, labels, scores, class_id=2, confidence_threshold=0.5
    )
    boxes_RegionKV, scores_RegionKV, labels_RegionKV = filter_overlapping(
        boxes_RegionKV, scores_RegionKV, labels_RegionKV, iou_threshold=0.001
    )
    boxes_exclude_RegionKV, labels_exclude_RegionKV, scores_exclude_RegionKV = remove_class_regions(
        boxes_RegionKV,
        scores_RegionKV,
        labels_RegionKV,
        boxes,
        labels,
        scores,
        iou_threshold=0.0001,
    )

    # Table
    boxes_Table, scores_Table, labels_Table = get_class(
        boxes_exclude_RegionKV,
        labels_exclude_RegionKV,
        scores_exclude_RegionKV,
        class_id=4,
        confidence_threshold=0.5,
    )
    boxes_Table, scores_Table, labels_Table = filter_overlapping(
        boxes_Table, scores_Table, labels_Table, iou_threshold=0.0001
    )
    boxes_exclude_RegionKV_table, labels_exclude_RegionKV_table, scores_exclude_RegionKV_table = (
        remove_class_regions(
            boxes_Table,
            scores_Table,
            labels_Table,
            boxes_exclude_RegionKV,
            labels_exclude_RegionKV,
            scores_exclude_RegionKV,
            iou_threshold=0.0001,
        )
    )

    # Figure
    boxes_fig, scores_fig, labels_fig = get_class(
        boxes_exclude_RegionKV_table,
        labels_exclude_RegionKV_table,
        scores_exclude_RegionKV_table,
        class_id=0,
        confidence_threshold=0.5,
    )
    boxes_fig, scores_fig, labels_fig = filter_overlapping(
        boxes_fig, scores_fig, labels_fig, iou_threshold=0.001
    )
    (
        boxes_exclude_RegionKV_table_Figure,
        labels_exclude_RegionKV_table_Figure,
        scores_exclude_RegionKV_table_Figure,
    ) = remove_class_regions(
        boxes_fig,
        scores_fig,
        labels_fig,
        boxes_exclude_RegionKV_table,
        labels_exclude_RegionKV_table,
        scores_exclude_RegionKV_table,
        iou_threshold=0.0001,
    )

    # Formula
    boxes_formula, scores_formula, labels_formula = get_class(
        boxes_exclude_RegionKV_table_Figure,
        labels_exclude_RegionKV_table_Figure,
        scores_exclude_RegionKV_table_Figure,
        class_id=1,
        confidence_threshold=0.4,
    )
    boxes_formula, scores_formula, labels_formula = filter_overlapping(
        boxes_formula, scores_formula, labels_formula, iou_threshold=0.001
    )
    (
        boxes_exclude_RegionKV_table_Figure_formula,
        labels_exclude_RegionKV_table_Figure_formula,
        scores_exclude_RegionKV_table_Figure_formula,
    ) = remove_class_regions(
        boxes_formula,
        scores_formula,
        labels_formula,
        boxes_exclude_RegionKV_table_Figure,
        labels_exclude_RegionKV_table_Figure,
        scores_exclude_RegionKV_table_Figure,
        iou_threshold=0.0001,
    )

    boxes, labels, scores = get_class_nms(
        boxes_exclude_RegionKV_table_Figure_formula,
        labels_exclude_RegionKV_table_Figure_formula,
        scores_exclude_RegionKV_table_Figure_formula,
        confidence_threshold=0.6,
        iou_thr=0.0001,
    )

    boxes_p = torch.cat([boxes_Table, boxes_RegionKV, boxes_fig, boxes_formula], dim=0)
    scores_p = torch.cat([scores_Table, scores_RegionKV, scores_fig, scores_formula], dim=0)
    labels_p = torch.cat([labels_Table, labels_RegionKV, labels_fig, labels_formula], dim=0)

    results = {
        "scores": scores_p.detach(),
        "labels": labels_p.detach(),
        "boxes": boxes_p.detach(),
    }

    results_text = {
        "scores": scores.detach(),
        "labels": labels.detach(),
        "boxes": boxes.detach(),
    }
    return results, results_text


def adaptive_nms_stage2(output, results_text):
    import torch

    labels = output["labels"]
    boxes = output["boxes"]
    scores = output["scores"]

    labels_text_stage1 = results_text["labels"]
    boxes_text_stage1 = results_text["boxes"]
    scores_text_stage1 = results_text["scores"]

    boxes = torch.cat([boxes, boxes_text_stage1], dim=0)
    scores = torch.cat([scores, scores_text_stage1], dim=0)
    labels = torch.cat([labels, labels_text_stage1], dim=0)

    # header
    boxes_header, scores_header, labels_header = get_class(
        boxes, labels, scores, class_id=3, confidence_threshold=0.6
    )
    boxes_header, scores_header, labels_header = filter_overlapping(
        boxes_header, scores_header, labels_header, iou_threshold=0.0001
    )

    # Text
    boxes_Text, scores_Text, labels_Text = get_class(
        boxes, labels, scores, class_id=5, confidence_threshold=0.6
    )
    boxes_Text, scores_Text, labels_Text = filter_overlapping(
        boxes_Text, scores_Text, labels_Text, iou_threshold=0.0001
    )
    boxes_exclude_Text, labels_exclude_Text, scores_exclude_Text = remove_class_regions(
        boxes_Text, scores_Text, labels_Text, boxes, labels, scores, iou_threshold=0.001
    )

    # Header overlap with text remove header
    boxes_header, scores_header, labels_header = remove_header_if_overlap_with_text(
        boxes_header, scores_header, labels_header, boxes_Text, iou_threshold=0.0001
    )

    boxes_exclude_Text, scores_exclude_Text, labels_exclude_Text = filter_overlapping(
        boxes_exclude_Text, scores_exclude_Text, labels_exclude_Text, iou_threshold=0.001
    )

    boxes = torch.cat([boxes_Text, boxes_header, boxes_exclude_Text], dim=0)
    scores = torch.cat([scores_Text, scores_header, scores_exclude_Text], dim=0)
    labels = torch.cat([labels_Text, labels_header, labels_exclude_Text], dim=0)

    results = {"scores": scores.detach(), "labels": labels.detach(), "boxes": boxes.detach()}

    return results


def adaptive_nms_stage3(output, iou_thr=0.001):

    labels = output["labels"]
    boxes = output["boxes"]
    scores = output["scores"]

    boxes, labels, scores = get_class_nms(
        boxes, labels, scores, confidence_threshold=0.0, iou_thr=0.0001
    )

    results = {"scores": scores.detach(), "labels": labels.detach(), "boxes": boxes.detach()}

    return results


def get_non_overlapping_boxes(
    boxes_text, scores_text, labels_text, boxes, labels, scores, iou_threshold=0.0001
):
    import torch
    from torchvision.ops import box_iou

    if isinstance(boxes_text, list):
        boxes_text = torch.stack(boxes_text).to("cuda")
    if isinstance(boxes, list):
        boxes = torch.stack(boxes).to("cuda")

    if boxes.numel() > 0:
        iou_matrix = box_iou(boxes_text, boxes)
        non_overlapping_mask = (iou_matrix <= iou_threshold).all(dim=1)
    else:
        non_overlapping_mask = torch.ones(boxes_text.shape[0], dtype=torch.bool)

    non_overlapping_indices = torch.where(non_overlapping_mask)[0]

    if isinstance(labels_text, list):
        labels_text = torch.tensor(labels_text)

    boxes_x_m2 = boxes_text[non_overlapping_indices]
    scores_x_m2 = scores_text[non_overlapping_indices]
    labels_x_m2 = labels_text[non_overlapping_indices]

    boxes_x_m2, scores_x_m2, labels_x_m2 = filter_overlapping(
        boxes_x_m2, scores_x_m2, labels_x_m2, iou_threshold=0.001
    )

    boxes = torch.cat([boxes, boxes_x_m2], dim=0)
    scores = torch.cat([scores, scores_x_m2], dim=0)
    labels = torch.cat([labels, labels_x_m2], dim=0)

    return boxes, scores, labels


def image_postprocess(image, bboxes):
    import numpy as np
    import cv2
    import torch
    from PIL import Image

    if image is None:
        raise ValueError("Error: The input 'image' is None!")

    if isinstance(image, Image.Image):
        image = np.array(image)
    elif isinstance(image, list):
        image = np.array(image)
    elif not isinstance(image, np.ndarray):
        raise TypeError("Error: The input 'image' must be a NumPy array, PIL Image, or list!")

    if len(image.shape) == 4 and image.shape[0] == 1:
        image = image.squeeze(0)

    if len(image.shape) == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)

    h, w = image.shape[:2]
    padding = 3

    for bbox in bboxes:
        x1 = max(0, int(bbox[0]) - padding)
        y1 = max(0, int(bbox[1]) - padding)
        x2 = min(w - 1, int(bbox[2]) + padding)
        y2 = min(h - 1, int(bbox[3]) + padding)
        cv2.rectangle(image, (x1, y1), (x2, y2), (255, 255, 255), thickness=-1)

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    thresh_tensor = torch.tensor(
        cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 15, 10),
        dtype=torch.uint8,
        device=device,
    )

    horizontal_kernel = torch.ones((1, 40), dtype=torch.uint8, device=device)
    vertical_kernel = torch.ones((40, 1), dtype=torch.uint8, device=device)

    horizontal_lines = cv2.morphologyEx(
        thresh_tensor.cpu().numpy(), cv2.MORPH_OPEN, horizontal_kernel.cpu().numpy(), iterations=2
    )
    vertical_lines = cv2.morphologyEx(
        thresh_tensor.cpu().numpy(), cv2.MORPH_OPEN, vertical_kernel.cpu().numpy(), iterations=2
    )

    horizontal_lines_tensor = torch.tensor(horizontal_lines, dtype=torch.uint8, device=device)
    vertical_lines_tensor = torch.tensor(vertical_lines, dtype=torch.uint8, device=device)

    lines_mask_tensor = torch.bitwise_or(horizontal_lines_tensor, vertical_lines_tensor)
    lines_mask = lines_mask_tensor.cpu().numpy()
    result = cv2.inpaint(image, lines_mask, inpaintRadius=2, flags=cv2.INPAINT_TELEA)

    return result


def slice_image(image, tile_size=640, overlap=50):
    from PIL import Image
    import numpy as np

    if isinstance(image, Image.Image):
        image = np.array(image)

    height, width = image.shape[:2]
    tiles = []
    coords = []

    step_size = tile_size - overlap

    for y in range(0, height, step_size):
        for x in range(0, width, step_size):
            # Handle edge cases
            x_end = min(x + tile_size, width)
            y_end = min(y + tile_size, height)

            # Adjust the starting point
            if x_end - x < tile_size:
                x = max(0, width - tile_size)
            if y_end - y < tile_size:
                y = max(0, height - tile_size)

            # Extract tile
            tile = image[y : y + tile_size, x : x + tile_size]
            tiles.append(Image.fromarray(tile))
            coords.append((x, y))

            # Stop inner loop
            if x + tile_size >= width:
                break

        # Stop outer loop
        if y + tile_size >= height:
            break

    return tiles, coords


def calculate_optimal_batch_size(model, tile_size=640, safety_factor=2):
    """
    Calculate optimal batch size based on model memory footprint and input size.

    Args:
        model: The RT-DETR-V2 model
        tile_size: Size of input tiles
        safety_factor: Safety factor to prevent OOM (default: 2)

    Returns:
        Optimal batch size
    """
    import torch

    if not torch.cuda.is_available():
        return 1

    # Get model's memory footprint
    model_memory = sum(p.numel() * p.element_size() for p in model.parameters())

    # Calculate input tensor memory per tile
    # tile_size × tile_size × 3 (RGB) × 4 (float32) bytes
    input_memory_per_tile = tile_size * tile_size * 3 * 4

    # Get available GPU memory
    total_memory = torch.cuda.get_device_properties(0).total_memory
    allocated_memory = torch.cuda.memory_allocated()
    free_memory = total_memory - allocated_memory

    # Calculate how many tiles we can fit
    memory_per_tile = input_memory_per_tile * 48

    # Calculate batch size
    max_batch_size = int((free_memory - model_memory) / (memory_per_tile * safety_factor))

    # Ensure batch size is reasonable
    return max(1, min(max_batch_size, 100))


def inference_with_slicing(image_processor, model, img, tile_size=640, overlap=50, threshold=0.5):
    import torch
    from torchvision.ops import nms

    # Slice image into tiles
    tiles, coords = slice_image(img, tile_size=tile_size, overlap=overlap)

    # Process tiles in batches
    all_boxes = []
    all_classes = []
    all_scores = []

    # Calculate optimal batch size
    batch_size = calculate_optimal_batch_size(model, tile_size)
    print(f"Original number of tiles: {len(tiles)}")
    print(f"Calculated optimal batch size: {batch_size}")

    # Process tiles in batches
    for i in range(0, len(tiles), batch_size):
        batch_tiles = tiles[i : i + batch_size]
        batch_coords = coords[i : i + batch_size]

        # Process batch
        inputs = image_processor(images=batch_tiles, return_tensors="pt")
        device = next(model.parameters()).device
        inputs = {k: v.to(device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = model(**inputs)

        # Post-process
        target_sizes = torch.tensor([(tile_size, tile_size)] * len(batch_tiles))
        results = image_processor.post_process_object_detection(
            outputs, target_sizes=target_sizes, threshold=threshold
        )

        # Adjust coordinates
        for result, (x_offset, y_offset) in zip(results, batch_coords):
            for score, label_id, box in zip(result["scores"], result["labels"], result["boxes"]):
                box[0] += x_offset
                box[1] += y_offset
                box[2] += x_offset
                box[3] += y_offset

                score, label = score.item(), label_id.item()
                box = [round(i, 2) for i in box.tolist()]

                all_scores.append(score)
                all_boxes.append(box)
                all_classes.append(label)

    # Non-maximum suppression to remove duplicates
    boxes_tensor = torch.tensor(all_boxes)
    scores_tensor = torch.tensor(all_scores)

    # NMS per class
    final_boxes = []
    final_classes = []
    final_scores = []

    unique_classes = set(all_classes)
    for class_label in unique_classes:
        class_indices = [i for i, c in enumerate(all_classes) if c == class_label]

        if len(class_indices) > 0:
            class_boxes = boxes_tensor[class_indices]
            class_scores = scores_tensor[class_indices]

            # NMS with IoU threshold
            keep_indices = nms(class_boxes, class_scores, iou_threshold=0.5)

            for idx in keep_indices:
                original_idx = class_indices[idx]
                final_boxes.append(all_boxes[original_idx])
                final_classes.append(all_classes[original_idx])
                final_scores.append(all_scores[original_idx])

    return final_boxes, final_classes, final_scores


def merge_overlapping_boxes_torch(boxes, scores, labels, iou_thresh=0.3):
    import torch
    from torchvision.ops import box_iou

    if len(boxes) == 0:
        return [], [], []

    boxes_tensor = torch.tensor(boxes, dtype=torch.float32)
    scores_tensor = torch.tensor(scores, dtype=torch.float32)
    labels_tensor = labels

    merged = False

    while True:
        num_boxes = len(boxes_tensor)
        if num_boxes <= 1:
            break

        iou_matrix = box_iou(boxes_tensor, boxes_tensor)
        to_merge = []

        used = set()
        for i in range(num_boxes):
            if i in used:
                continue
            overlaps = (iou_matrix[i] > iou_thresh).nonzero(as_tuple=False).flatten().tolist()
            overlaps = [j for j in overlaps if j not in used and j != i]

            if overlaps:
                group_indices = [i] + overlaps
                used.update(group_indices)
                group_boxes = boxes_tensor[group_indices]

                merged_box = torch.tensor(
                    [
                        torch.min(group_boxes[:, 0]),
                        torch.min(group_boxes[:, 1]),
                        torch.max(group_boxes[:, 2]),
                        torch.max(group_boxes[:, 3]),
                    ]
                )
                merged_score = torch.max(scores_tensor[group_indices])
                merged_label = labels_tensor[group_indices[0]]

                to_merge.append((merged_box, merged_score, merged_label))
                merged = True
            else:
                to_merge.append((boxes_tensor[i], scores_tensor[i], labels_tensor[i]))

        if not merged:
            break

        # Prepare new tensors for next pass
        boxes_tensor = torch.stack([item[0] for item in to_merge])
        scores_tensor = torch.stack(
            [
                item[1] if isinstance(item[1], torch.Tensor) else torch.tensor(item[1])
                for item in to_merge
            ]
        )
        labels_tensor = [item[2] for item in to_merge]
        merged = False

    # Convert back to lists
    final_boxes = boxes_tensor.tolist()
    final_scores = scores_tensor.tolist()
    final_labels = labels_tensor

    return final_boxes, final_scores, final_labels


def process_strikethrough_and_char_detection(page_images, model, image_processor):
    import numpy as np
    import cv2

    strike_results = []

    device = next(model.parameters()).device
    model = model.to(device)

    scale_factor = 0.5
    for img in page_images:

        img_np = np.array(img)
        # inference on strikethrough model
        import time

        start_time = time.time()
        boxes_s1, labels_s1, scores_s1 = inference_with_slicing(
            image_processor=image_processor,
            model=model,
            img=img_np,
            tile_size=640,
            overlap=50,
            threshold=0.5,
        )
        end_time = time.time()
        print(f"Time taken for strikethrough model: {end_time - start_time} seconds")

        img_with_white_boxes = img_np.copy()
        for box in boxes_s1:
            x_min, y_min, x_max, y_max = map(int, box)
            cv2.rectangle(
                img_with_white_boxes,
                (x_min, y_min),
                (x_max, y_max),
                color=(255, 255, 255),
                thickness=-1,
            )

        start_time = time.time()
        boxes_s2, labels_s2, scores_s2 = inference_with_slicing(
            image_processor=image_processor,
            model=model,
            img=img_with_white_boxes,
            tile_size=640,
            overlap=50,
            threshold=0.5,
        )
        end_time = time.time()
        print(f"Time taken for strikethrough model 222: {end_time - start_time} seconds")

        boxes_s = boxes_s1 + boxes_s2
        labels_s = labels_s1 + labels_s2
        scores_s = scores_s1 + scores_s2

        # Scale the bounding boxes
        scaled_boxes = []
        for box in boxes_s:
            x1, y1, x2, y2 = box
            x1 = int(x1 * scale_factor)
            y1 = int(y1 * scale_factor)
            x2 = int(x2 * scale_factor)
            y2 = int(y2 * scale_factor)
            scaled_boxes.append([x1, y1, x2, y2])

        start_time = time.time()
        merged_boxes, merged_scores, merged_labels = merge_overlapping_boxes_torch(
            scaled_boxes, scores_s, labels_s, iou_thresh=0.001
        )
        end_time = time.time()
        print(f"Time taken for merge_overlapping_boxes_torch: {end_time - start_time} seconds")

        strike_results.append(
            {"boxes": merged_boxes, "scores": merged_scores, "labels": merged_labels}
        )

    return strike_results


def _prefetch_strikethrough_model():
    """Bake the strikethrough detector weights into the Modal image."""
    from transformers import AutoImageProcessor, AutoModelForObjectDetection

    AutoImageProcessor.from_pretrained(
        STRIKETHROUGH_DETECTOR_HF_REPO, revision=STRIKETHROUGH_DETECTOR_REVISION
    )
    AutoModelForObjectDetection.from_pretrained(
        STRIKETHROUGH_DETECTOR_HF_REPO, revision=STRIKETHROUGH_DETECTOR_REVISION
    )


image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch")
    .pip_install("opencv-python-headless")
    .pip_install("numpy")
    .pip_install("transformers")
    .pip_install("torchvision")
    .pip_install("huggingface_hub")
    .pip_install("tensorlake")
    .add_local_python_source("tensorlake_docai", copy=True)
    .run_function(_prefetch_strikethrough_model)
)
app = modal.App(STRIKETHROUGH_APP_NAME)


@app.cls(
    image=image,
    gpu="A100-40GB",
    timeout=30 * 60,
    memory=16384,  # 16 GB in MiB (16 * 1024)
)
class StrikethroughDetection:
    """
    Modal class for strikethrough detection with model caching.

    The model is loaded once per container using @enter, and then reused
    for multiple inference calls, should dramatically reduce overhead.
    """

    @modal.enter()
    def load_model(self):
        """Load the strikethrough detection model once when the container starts."""
        from transformers import AutoImageProcessor, AutoModelForObjectDetection

        print(
            " Loading strikethrough detection model in Modal container (one-time initialization)..."
        )

        try:
            print(
                f"Initializing strikethrough model from HF repo: {STRIKETHROUGH_DETECTOR_HF_REPO}@{STRIKETHROUGH_DETECTOR_REVISION}"
            )
            self._STRIKE_PROCESSOR = AutoImageProcessor.from_pretrained(
                STRIKETHROUGH_DETECTOR_HF_REPO,
                revision=STRIKETHROUGH_DETECTOR_REVISION,
            )
            self._STRIKE_MODEL = (
                AutoModelForObjectDetection.from_pretrained(
                    STRIKETHROUGH_DETECTOR_HF_REPO,
                    revision=STRIKETHROUGH_DETECTOR_REVISION,
                )
                .to("cuda")
                .eval()
            )

            print(" Strikethrough detection model loaded and cached in Modal container")
        except Exception as e:
            print(f"✗ Model loading failed: {e}")
            raise

    @modal.method()
    def erase_strikethrough_lines(self, page_images):
        """
        Run strikethrough detection using the cached model.

        Args:
            page_images: List of page images to process

        Returns:
            Results from strikethrough detection processing
        """
        print(
            f"Running strikethrough detection on {len(page_images)} page images with cached model..."
        )

        # Use the cached model and processor
        return process_strikethrough_and_char_detection(
            page_images, self._STRIKE_MODEL, self._STRIKE_PROCESSOR
        )


def call_adaptive_threshold_stage(page_images):
    with modal.enable_output():
        # Use Modal's class lookup to get the hydrated class
        strikethrough_cls = modal.Cls.from_name(
            STRIKETHROUGH_APP_NAME,
            "StrikethroughDetection",
            environment_name=modal_environment_name(),
        )

        # Modal will automatically reuse containers and cached models
        return strikethrough_cls().erase_strikethrough_lines.remote(page_images)
