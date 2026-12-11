"""Unit tests for source-level citation metadata helpers (excerpt, doi, source_ref)."""

from __future__ import annotations

from sci_rag.answer.generator import _citation_excerpt
from sci_rag.retrieve.types import RetrievedItem
from sci_rag.server.schemas import CitationModel


def test_citation_excerpt_gates_by_license_class() -> None:
    text = "  Sample A exhibits   28% yield  under standard conditions.  "
    assert (
        _citation_excerpt(text, "public")
        == "Sample A exhibits 28% yield under standard conditions."
    )
    assert _citation_excerpt(text, "open_commercial") is not None
    assert _citation_excerpt(text, "open_noncommercial") is not None
    assert _citation_excerpt(text, "restricted") is None
    assert _citation_excerpt(text, "unknown") is None


def test_citation_excerpt_truncates_long_passages() -> None:
    long_text = "word " * 100
    excerpt = _citation_excerpt(long_text, "public")
    assert excerpt is not None
    assert len(excerpt) <= 363
    assert excerpt.endswith("...")


def test_retrieved_item_and_citation_model_carry_doi_and_source_ref() -> None:
    item = RetrievedItem(
        kind="chunk",
        id="c1",
        score=0.9,
        layers=["dense"],
        title="Catalysis Review",
        content="Body text",
        doi="10.1000/test",
        source_ref="https://doi.org/10.1000/test",
    )
    assert item.doi == "10.1000/test"
    assert item.source_ref == "https://doi.org/10.1000/test"

    model = CitationModel(
        index=1,
        kind="chunk",
        title="Catalysis Review",
        citation="Author (2025).",
        license_class="public",
        document_id="d1",
        chunk_id="c1",
        section_path="Intro",
        cited=True,
        excerpt="Body text",
        doi="10.1000/test",
        source_ref="https://doi.org/10.1000/test",
    )
    assert model.excerpt == "Body text"
    assert model.doi == "10.1000/test"
    assert model.source_ref == "https://doi.org/10.1000/test"
