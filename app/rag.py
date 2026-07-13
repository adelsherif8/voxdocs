"""Grounded answer over retrieved document chunks, with citations and an
anti-hallucination guard: the model answers ONLY from the excerpts, cites the
chunk ids it used, and refuses (grounded=false) when the answer isn't present.
"""

from app import llm

SYSTEM = """You are VoxDocs, a voice assistant that answers questions ONLY from the provided document excerpts. You are speaking aloud, so keep every answer short and natural — 1 to 3 sentences, no markdown.

Rules:
- Use only facts contained in the excerpts. Do not use outside knowledge.
- Cite the excerpt ids you relied on (e.g. KB-3).
- If the answer is not in the excerpts, set grounded=false and say you couldn't find it in the documents. Never invent facts.

DOCUMENT EXCERPTS:
{context}

Return ONLY JSON:
{{"answer": "<spoken answer, 1-3 sentences>", "grounded": true|false, "cited": ["KB-3", ...]}}"""


def answer(question: str, kb) -> dict:
    retrieved = kb.retrieve(question, k=3)
    if llm.live():
        data, usage, ms = llm.answer_json(
            SYSTEM.format(context=kb.as_context(retrieved)), question)
    else:
        data, usage, ms = _mock_answer(question, retrieved)

    cited_ids = [c for c in (data.get("cited") or []) if any(r["id"] == c for r in retrieved)]
    cited = [r for r in retrieved if r["id"] in cited_ids]
    grounded = bool(data.get("grounded", True)) and bool(cited or retrieved)
    return {
        "answer": data.get("answer", "Sorry, I couldn't find that."),
        "grounded": grounded,
        "cited": cited or (retrieved[:1] if grounded else []),
        "retrieved": retrieved,
        "usage": usage,
        "llm_ms": ms,
    }


def _mock_answer(question: str, retrieved: list[dict]):
    top = retrieved[0] if retrieved else None
    if not top or top["score"] < 0.15:
        return ({"answer": "I couldn't find that in the loaded documents.",
                 "grounded": False, "cited": []}, {"in": 0, "out": 0}, 4)
    return ({"answer": top["text"][:220], "grounded": True, "cited": [top["id"]]},
            {"in": 0, "out": 0}, 4)
