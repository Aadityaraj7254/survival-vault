
import pytest
from pydantic import ValidationError

from vault.schema import Chunk


def make_chunk(**overrides):
    data = {
        "id": "wikem:Test_Article#1",
        "text": "This is a sample article chunk for testing.",
        "title": "Test Article",
        "breadcrumb": "Test Article > Overview",
        "source": "wikem",
        "path": "Test_Article",
        "domain": "medical",
    }
    data.update(overrides)
    return Chunk(**data)


def test_valid_wikem_chunk():
    chunk = make_chunk()

    assert chunk.source == "wikem"
    assert chunk.domain == "medical"
    assert chunk.license == "UNKNOWN"
    assert chunk.image_paths == []


def test_valid_ifixit_chunk():
    chunk = make_chunk(
        id="ifixit:Example#1",
        source="ifixit",
        domain="repair",
        path="Example",
    )

    assert chunk.source == "ifixit"
    assert chunk.domain == "repair"


def test_chunk_preserves_image_paths():
    paths = ["images/example.jpg", "/I/example.png"]

    chunk = make_chunk(image_paths=paths)

    assert chunk.image_paths == paths


def test_invalid_source_is_rejected():
    with pytest.raises(ValidationError):
        make_chunk(source="unknown")


def test_invalid_domain_is_rejected():
    with pytest.raises(ValidationError):
        make_chunk(domain="unknown")
