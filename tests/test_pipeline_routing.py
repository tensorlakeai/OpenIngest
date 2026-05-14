# SPDX-License-Identifier: Apache-2.0
"""Pipeline-level routing integration test.

Exercises the real routing predicates against constructed `ParseRequest` and
`ParseResult` objects — no network, no provider clients, no LLMs. The intent
is to lock in the public contract: for each supported `ocr_model`, the
file-convertor stage routes to the correct OCR provider task; once OCR
finishes, the post-OCR stage routes to output formatting, structured
extraction, or VLM extraction based on the request flags + actual document
content.

This is the highest-leverage pipeline test we can write without standing up
the full tensorlake workflow runtime.
"""

import pytest

from tensorlake_docai.models.intermediate_objects import ParseResult
from tensorlake_docai.models.layout_objects import (
    DocumentLayout,
    PageLayout,
    PageLayoutElement,
)
from tensorlake_docai.pipeline import routing
from tensorlake_docai.pipeline.api import PageFragmentType, ParseRequest

# ---- fixtures -------------------------------------------------------------


def _pdf_request(**overrides) -> ParseRequest:
    return ParseRequest(
        file_name="x.pdf",
        mime_type="application/pdf",
        file_bytes="aGVsbG8=",  # base64("hello")
        **overrides,
    )


def _text_request(**overrides) -> ParseRequest:
    return ParseRequest(
        file_name="x.txt",
        mime_type="text/plain",
        file_bytes="aGVsbG8=",
        **overrides,
    )


def _element(fragment_type: PageFragmentType, ocr_text: str = "") -> PageLayoutElement:
    return PageLayoutElement(
        bbox=(0.0, 0.0, 100.0, 100.0),
        fragment_type=fragment_type,
        score=0.99,
        ocr_text=ocr_text,
    )


def _parse_result(request: ParseRequest, elements: list[PageLayoutElement]) -> ParseResult:
    page = PageLayout(elements=elements, shape=(100, 100), page_number=1)
    layout = DocumentLayout(pages=[page], scale_factor=1.0, total_pages=1)
    return ParseResult(document_layout=layout, request=request)


# ---- ocr_model → provider routing ----------------------------------------


# NOTE on routing semantics: `file_convertor_should_go_to_full_page_azure` is
# the catch-all "default" predicate — it returns True for every non-text file
# that needs OCR, regardless of ocr_model. The other provider predicates are
# more specific (they check `get_internal_ocr_service(ocr_model)`). At runtime,
# the more-specific edge wins. So these tests verify each model-specific
# predicate fires for its own model and only its own model.

SPECIFIC_PROVIDER_PREDICATES = {
    "textract": routing.file_convertor_should_go_to_full_page_textract,
    "dotsocr-cloud": routing.file_convertor_should_go_to_on_premise_pipeline,
    "dotsocr-local": routing.file_convertor_should_go_to_on_premise_gpu_pipeline,
    "gemini": routing.file_convertor_should_go_to_full_page_gemini,
}


@pytest.mark.parametrize("ocr_model,predicate", list(SPECIFIC_PROVIDER_PREDICATES.items()))
def test_specific_provider_predicate_matches_its_model(ocr_model, predicate):
    req = _pdf_request(ocr_model=ocr_model)
    assert predicate(req), f"{predicate.__name__} should match for {ocr_model}"
    # And every *other* specific predicate must reject this model
    for other_model, other_pred in SPECIFIC_PROVIDER_PREDICATES.items():
        if other_model == ocr_model:
            continue
        assert not other_pred(req), f"{other_pred.__name__} should NOT match for {ocr_model}"


def test_azure_di_falls_through_to_azure_default():
    """azure-di has no specific predicate — it relies on the Azure default
    catch-all. Verify none of the specific predicates pick it up, and the
    default does."""
    req = _pdf_request(ocr_model="azure-di")
    for pred in SPECIFIC_PROVIDER_PREDICATES.values():
        assert not pred(req), f"{pred.__name__} unexpectedly matched azure-di"
    assert routing.file_convertor_should_go_to_full_page_azure(req)


def test_text_file_skips_ocr_and_goes_to_output_formatter():
    req = _text_request()
    assert routing.file_convertor_should_go_to_output_formatter(req)
    assert not routing.file_convertor_should_go_to_full_page_azure(req)


def test_text_file_with_structured_extraction_goes_to_structured_extraction():
    from tensorlake_docai.pipeline.api import StructuredExtractionRequest

    req = _text_request(
        structured_extraction=StructuredExtractionRequest(
            json_schema='{"type":"object"}',
            schema_name="x",
        )
    )
    assert routing.file_convertor_should_go_to_structured_extraction(req)
    assert not routing.file_convertor_should_go_to_output_formatter(req)


def test_unknown_ocr_model_raises_value_error():
    with pytest.raises(ValueError):
        routing.get_internal_ocr_service("model99")


# ---- post-OCR routing: bare parse → output formatter ---------------------


def test_post_ocr_bare_request_goes_to_output_formatter():
    req = _pdf_request()
    parse_result = _parse_result(req, [_element(PageFragmentType.TEXT, "hello")])

    assert routing.ocr_should_go_to_output_formatter(req)
    assert not routing.ocr_should_go_to_structured_extraction(req, parse_result)
    assert not routing.ocr_should_go_to_vlm_extraction(req, parse_result)


# ---- post-OCR routing: structured extraction requested -------------------


def test_post_ocr_structured_extraction_routes_to_se():
    from tensorlake_docai.pipeline.api import StructuredExtractionRequest

    req = _pdf_request(
        ocr_model="azure-di",
        structured_extraction=StructuredExtractionRequest(
            json_schema='{"type":"object"}',
            schema_name="x",
        ),
    )
    parse_result = _parse_result(req, [_element(PageFragmentType.TEXT, "hello")])

    assert routing.ocr_should_go_to_structured_extraction(req, parse_result)
    assert not routing.ocr_should_go_to_output_formatter(req)
    assert not routing.ocr_should_go_to_vlm_extraction(req, parse_result)


# ---- post-OCR routing: VLM tasks gated by document content ---------------


def test_table_summarization_skipped_when_no_tables_found():
    req = _pdf_request(ocr_model="azure-di", table_summarization=True)
    parse_result = _parse_result(req, [_element(PageFragmentType.TEXT, "no tables here")])

    # table_summarization=True but document has no tables → don't go to VLM
    assert not routing.ocr_should_go_to_vlm_extraction(req, parse_result)
    assert routing.ocr_should_go_to_output_formatter(req) is False  # gate is set
    # Note: ocr_should_go_to_output_formatter is purely flag-driven, so it
    # returns False whenever any VLM-like flag is set, regardless of content.


def test_table_summarization_routes_to_vlm_when_tables_present():
    req = _pdf_request(ocr_model="azure-di", table_summarization=True)
    parse_result = _parse_result(req, [_element(PageFragmentType.TABLE)])

    assert routing.ocr_should_go_to_vlm_extraction(req, parse_result)


def test_figure_summarization_routes_to_vlm_when_figures_present():
    req = _pdf_request(ocr_model="azure-di", figure_summarization=True)
    parse_result = _parse_result(req, [_element(PageFragmentType.FIGURE)])

    assert routing.ocr_should_go_to_vlm_extraction(req, parse_result)


def test_dotsocr_cloud_never_routes_to_vlm():
    """dotsocr-cloud already does VLM-style work; the post-OCR VLM hop is
    skipped."""
    req = _pdf_request(ocr_model="dotsocr-cloud", figure_summarization=True)
    parse_result = _parse_result(req, [_element(PageFragmentType.FIGURE)])

    assert not routing.ocr_should_go_to_vlm_extraction(req, parse_result)


# ---- should_skip_ocr -----------------------------------------------------


def test_should_skip_ocr_default_false():
    assert not routing.should_skip_ocr(_pdf_request())


def test_should_skip_ocr_when_structured_extraction_says_so():
    from tensorlake_docai.pipeline.api import StructuredExtractionRequest

    req = _pdf_request(
        structured_extraction=StructuredExtractionRequest(
            json_schema='{"type":"object"}',
            schema_name="x",
            skip_ocr=True,
        )
    )
    assert routing.should_skip_ocr(req)
