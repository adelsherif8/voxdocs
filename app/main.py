"""VoxDocs — voice + RAG document assistant. API + browser UI."""

import os
import time

from fastapi import FastAPI, Request, UploadFile, File
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.templating import Jinja2Templates

from app import llm, tracing
from app.kb import KnowledgeBase
from app.rag import answer as rag_answer

_HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
templates = Jinja2Templates(directory=os.path.join(_HERE, "templates"))

KB = KnowledgeBase()
LATENCIES: list[int] = []

app = FastAPI(title="VoxDocs")

SAMPLES = [
    "What is your refund policy?",
    "How do I reset my password?",
    "What are your support hours?",
    "How much does the Pro plan cost?",
    "Is my data encrypted?",
]


def _run(question: str, stt_ms: int = 0) -> dict:
    t0 = time.perf_counter()
    result = rag_answer(question, KB)
    tts_b64, tts_ms = "", 0
    if llm.live() and result.get("answer"):
        try:
            tts_b64, tts_ms = llm.speak(result["answer"])
        except Exception:
            pass
    total = int((time.perf_counter() - t0) * 1000) + stt_ms
    latency = {"stt": stt_ms, "llm": result.get("llm_ms", 0), "tts": tts_ms, "total": total}
    if stt_ms:
        LATENCIES.append(total)
    trace_url = tracing.trace_ask(question, result, latency)
    return {
        "question": question, "answer": result["answer"], "grounded": result["grounded"],
        "cited": result["cited"], "retrieved": result["retrieved"],
        "reply_audio": tts_b64, "latency": latency, "trace_url": trace_url, "mode": llm.mode(),
    }


@app.get("/", response_class=HTMLResponse)
def index(request: Request):
    return templates.TemplateResponse(request, "index.html", {
        "mode": llm.mode(), "langfuse": tracing.configured(),
        "docs": KB.docs(), "chunks": len(KB.chunks), "samples": SAMPLES,
    })


@app.post("/ask/voice")
async def ask_voice(audio: UploadFile = File(...)):
    if not llm.live():
        return JSONResponse({"error": "Voice needs OPENAI_API_KEY. Use text mode."}, status_code=400)
    data = await audio.read()
    try:
        text, stt_ms = llm.transcribe(data, audio.filename or "audio.webm")
    except Exception as e:
        return JSONResponse({"error": f"Transcription failed: {e}"}, status_code=500)
    if not text:
        return JSONResponse({"error": "Didn't catch that — please try again."}, status_code=200)
    return _run(text, stt_ms)


@app.post("/ask/text")
async def ask_text(request: Request):
    body = await request.json()
    text = (body.get("text") or "").strip()
    if not text:
        return JSONResponse({"error": "empty"}, status_code=400)
    return _run(text)


@app.post("/add-doc")
async def add_doc(request: Request):
    body = await request.json()
    title = (body.get("title") or "Uploaded document").strip()
    text = (body.get("text") or "").strip()
    if len(text) < 20:
        return JSONResponse({"error": "Please paste at least a couple of sentences."}, status_code=400)
    added = KB.add_document(title, text)
    return {"added_chunks": added, "docs": KB.docs(), "total_chunks": len(KB.chunks)}


@app.get("/kb")
def kb_info():
    n = len(LATENCIES)
    return {"docs": KB.docs(), "chunks": len(KB.chunks),
            "avg_latency_ms": round(sum(LATENCIES) / n) if n else 0}


@app.get("/health")
def health():
    return {"ok": True, "mode": llm.mode(), "langfuse": tracing.configured()}
