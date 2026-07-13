"""OpenAI wrapper: Whisper STT, GPT-4o grounded answers, OpenAI TTS, embeddings.
Degrades to a text + browser-speech fallback when OPENAI_API_KEY is absent.
"""

import os
import time
import json
import math
import base64
import hashlib

CHAT_MODEL = os.getenv("VD_MODEL", "gpt-4o")
TTS_MODEL = os.getenv("VD_TTS_MODEL", "tts-1")
TTS_VOICE = os.getenv("VD_TTS_VOICE", "shimmer")
STT_MODEL = os.getenv("VD_STT_MODEL", "whisper-1")
EMBED_MODEL = os.getenv("VD_EMBED_MODEL", "text-embedding-3-small")


def live() -> bool:
    return bool(os.getenv("OPENAI_API_KEY"))


def mode() -> str:
    return "openai" if live() else "mock"


_client = None


def _get_client():
    global _client
    if _client is None:
        from openai import OpenAI
        _client = OpenAI()
    return _client


def transcribe(audio_bytes: bytes, filename: str = "audio.webm") -> tuple[str, int]:
    t0 = time.perf_counter()
    r = _get_client().audio.transcriptions.create(model=STT_MODEL, file=(filename, audio_bytes))
    return r.text.strip(), int((time.perf_counter() - t0) * 1000)


def answer_json(system: str, user: str) -> tuple[dict, dict, int]:
    t0 = time.perf_counter()
    r = _get_client().chat.completions.create(
        model=CHAT_MODEL, temperature=0.2,
        response_format={"type": "json_object"},
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
    )
    ms = int((time.perf_counter() - t0) * 1000)
    data = json.loads(r.choices[0].message.content)
    return data, {"in": r.usage.prompt_tokens, "out": r.usage.completion_tokens}, ms


def speak(text: str) -> tuple[str, int]:
    t0 = time.perf_counter()
    r = _get_client().audio.speech.create(model=TTS_MODEL, voice=TTS_VOICE, input=text[:900])
    audio = r.content if hasattr(r, "content") else r.read()
    return base64.b64encode(audio).decode(), int((time.perf_counter() - t0) * 1000)


def embed(texts: list[str]) -> list[list[float]]:
    if live():
        r = _get_client().embeddings.create(model=EMBED_MODEL, input=texts)
        return [d.embedding for d in r.data]
    return [_mock_embed(t) for t in texts]


def _mock_embed(text: str, dim: int = 256) -> list[float]:
    v = [0.0] * dim
    for tok in _toks(text):
        v[int(hashlib.md5(tok.encode()).hexdigest(), 16) % dim] += 1.0
    n = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / n for x in v]


def _toks(t: str) -> list[str]:
    return [x for x in "".join(c.lower() if c.isalnum() else " " for c in t).split() if len(x) > 1]


def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a)) or 1.0
    nb = math.sqrt(sum(y * y for y in b)) or 1.0
    return dot / (na * nb)
