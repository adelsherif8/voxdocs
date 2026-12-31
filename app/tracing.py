"""Langfuse tracing for a voice-RAG turn: STT -> retrieve -> LLM -> TTS."""
import os

_lf = None


def configured() -> bool:
    return bool(os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY"))


def _client():
    global _lf
    if _lf is None:
        from langfuse import Langfuse
        _lf = Langfuse()
    return _lf


def trace_ask(question: str, result: dict, latency: dict) -> str | None:
    if not configured():
        return None
    try:
        lf = _client()
        with lf.start_as_current_observation(
            as_type="span", name="voice-rag-turn", input={"question": question},
        ) as root:
            if latency.get("stt"):
                with lf.start_as_current_observation(as_type="span", name="whisper-stt") as s:
                    s.update(output={"transcript": question, "ms": latency["stt"]})
            with lf.start_as_current_observation(
                    as_type="span", name="retrieve",
                    input={"question": question}) as r:
                r.update(output={"chunks": [c["id"] for c in result.get("retrieved", [])]})
            with lf.start_as_current_observation(
                    as_type="generation", name="answer",
                    model=_chat_model(), input={"question": question}) as g:
                g.update(output={"answer": result.get("answer"),
                                 "grounded": result.get("grounded"),
                                 "cited": [c["id"] for c in result.get("cited", [])]},
                         usage_details={"input": result.get("usage", {}).get("in", 0),
                                        "output": result.get("usage", {}).get("out", 0)})
            if latency.get("tts"):
                with lf.start_as_current_observation(as_type="span", name="openai-tts") as t:
                    t.update(output={"ms": latency["tts"]})
            root.update(output={"answer": result.get("answer"),
                                "grounded": result.get("grounded"),
                                "total_ms": latency.get("total")})
            url = lf.get_trace_url()
        lf.flush()
        return url
    except Exception:
        return None


def _chat_model() -> str:
    from app.llm import CHAT_MODEL
    return CHAT_MODEL
