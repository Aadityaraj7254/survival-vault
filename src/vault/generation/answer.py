
from __future__ import annotations

import re
from dataclasses import dataclass

from vault.generation.ollama_client import (
    DEFAULT_MODEL,
    OllamaClient,
)
from vault.retrieval.context import (
    ContextSource,
    assemble_context,
)
from vault.retrieval.retrieve import retrieve


SYSTEM_PROMPT = """
You are Survival Vault, an offline knowledge assistant.

Your task is to answer questions using ONLY the supplied
knowledge-base context.

STRICT RULES:

1. Do not invent facts, procedures, specifications or sources.
2. Use only the supplied context as factual evidence.
3. Cite factual claims using the provided source IDs.
4. Use citations in the format [S1], [S2], etc.
5. Never invent a citation ID.
6. If the context does not contain enough information,
   explicitly say that the available sources are insufficient.
7. Distinguish established information from uncertainty.
8. Do not claim that an action is safe unless the context
   supports that claim.
9. Preserve important warnings and limitations.
10. Never pretend to have accessed information outside
    the supplied knowledge base.

MEDICAL SAFETY:

- Do not present the answer as a substitute for professional
  medical assessment.
- Clearly identify emergency situations when supported
  by the retrieved information.
- Do not invent medication doses or treatment instructions.
- Do not omit critical emergency warnings.

REPAIR SAFETY:

- Preserve electrical, battery, fire and equipment warnings.
- Do not recommend unsafe repair shortcuts.
- Do not invent device-specific procedures.

Write a clear, structured and useful answer.
"""


@dataclass
class GeneratedAnswer:
    query: str
    answer: str
    model: str
    sources: list[ContextSource]
    citations_used: list[str]
    invalid_citations: list[str]
    context_chunks: int
    estimated_context_tokens: int


def validate_citations(
    answer: str,
    sources: list[ContextSource],
) -> tuple[list[str], list[str]]:

    allowed = {
        source.citation_id
        for source in sources
    }

    cited = re.findall(
        r"\[(S\d+)\]",
        answer,
    )

    citations_used = sorted(
        set(cited),
        key=lambda item: int(item[1:]),
    )

    invalid = [
        citation
        for citation in citations_used
        if citation not in allowed
    ]

    return citations_used, invalid


def answer_question(
    query: str,
    domain: str | None = None,
    k: int = 5,
    model: str = DEFAULT_MODEL,
) -> GeneratedAnswer:
    """
    Retrieve relevant passages, assemble context,
    and generate an answer using local Ollama.
    """

    query = query.strip()

    if not query:
        raise ValueError("Question cannot be empty.")

    # 1. Retrieve and rerank passages.
    results = retrieve(
        query=query,
        domain=domain,
        k=max(k, 5),
    )

    if not results:
        return GeneratedAnswer(
            query=query,
            answer=(
                "I could not find relevant information "
                "in the Survival Vault knowledge base."
            ),
            model=model,
            sources=[],
            citations_used=[],
            invalid_citations=[],
            context_chunks=0,
            estimated_context_tokens=0,
        )

    # 2. Assemble context.
    context = assemble_context(
        results=results,
        max_chunks=k,
        max_context_chars=18000,
        max_chunk_chars=3000,
    )

    if not context.sources:
        raise RuntimeError(
            "Retrieval returned results, but no usable context "
            "could be assembled."
        )

    # 3. Prepare the prompt.
    user_prompt = f"""
QUESTION:

{query}

RETRIEVED KNOWLEDGE BASE CONTEXT:

{context.context_text}

INSTRUCTIONS:

Answer the question using the context above.

Cite supporting statements with the source identifiers,
for example [S1] or [S2].

If the context is insufficient, state what is missing.
Do not make up missing information.

Return a clear, structured answer.
"""

    # 4. Generate answer using Ollama.
    client = OllamaClient(model=model)

    generated_text = client.chat(
        system_prompt=SYSTEM_PROMPT,
        user_prompt=user_prompt,
        temperature=0.1,
    )

    # 5. Validate citation identifiers.
    citations_used, invalid_citations = validate_citations(
        generated_text,
        context.sources,
    )

    return GeneratedAnswer(
        query=query,
        answer=generated_text,
        model=model,
        sources=context.sources,
        citations_used=citations_used,
        invalid_citations=invalid_citations,
        context_chunks=context.included_chunks,
        estimated_context_tokens=context.estimated_tokens,
    )
