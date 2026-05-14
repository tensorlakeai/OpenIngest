# SPDX-License-Identifier: Apache-2.0
"""Routing-table invariants — guards against silently dropping a provider
or accidentally re-introducing the dropped `model06` (Marker)."""

from tensorlake_docai.pipeline.routing import OCR_MODEL_MAPPING


def test_supported_models():
    assert set(OCR_MODEL_MAPPING) == {
        "dotsocr-cloud",
        "dotsocr-local",
        "azure-di",
        "textract",
        "gemini",
    }


def test_marker_is_dropped():
    assert "model06" not in OCR_MODEL_MAPPING
    assert "marker" not in OCR_MODEL_MAPPING.values()


def test_provider_strings_stable():
    # Internal service identifiers — used by the routing predicates.
    assert OCR_MODEL_MAPPING["dotsocr-cloud"] == "on-premise"
    assert OCR_MODEL_MAPPING["dotsocr-local"] == "on-premise-gpu"
    assert OCR_MODEL_MAPPING["azure-di"] == "azure"
    assert OCR_MODEL_MAPPING["textract"] == "textract"
    assert OCR_MODEL_MAPPING["gemini"] == "gemini"
