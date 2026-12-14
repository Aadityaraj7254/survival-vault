
from types import SimpleNamespace

from vault.retrieval.context import assemble_context


def make_chunk(
    chunk_id: str,
    title: str,
    text: str,
):
    return SimpleNamespace(
        id=chunk_id,
        title=title,
        breadcrumb="Test section",
        text=text,
        source="ifixit",
        path="Example/Article",
        domain="repair",
        license="Example license",
    )


def main():

    chunks = [
        make_chunk(
            "chunk-1",
            "Laptop Speaker Replacement",
            "Disconnect the battery before replacing the speaker.",
        ),
        make_chunk(
            "chunk-2",
            "Duplicate Speaker Article",
            "Disconnect the battery before replacing the speaker.",
        ),
        make_chunk(
            "chunk-3",
            "Laptop Audio Diagnosis",
            "Inspect the speaker connector and cable.",
        ),
    ]

    context = assemble_context(chunks)

    assert context.included_chunks == 2
    assert context.removed_duplicates == 1
    assert len(context.sources) == 2

    assert "[S1]" in context.context_text
    assert "[S2]" in context.context_text

    print("CONTEXT ASSEMBLY TEST PASSED")
    print("Included:", context.included_chunks)
    print("Duplicates removed:", context.removed_duplicates)
    print("Estimated tokens:", context.estimated_tokens)


if __name__ == "__main__":
    main()
