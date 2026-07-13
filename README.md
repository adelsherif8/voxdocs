# VoxDocs — Talk to Your Documents (Voice + RAG)

Ask a question **out loud** — VoxDocs transcribes it, searches your document set,
and **speaks back a grounded, cited answer** (or an honest "I couldn't find that").

**Live demo:** _(deployed on Vercel)_ · speak, or type.

## One spoken turn
```
Speak (browser mic) → Whisper STT → retrieve relevant passages (embeddings)
   → GPT-4o answers ONLY from those passages, with citations → OpenAI TTS speaks back
```

- **Voice + RAG** — the combination that matters: a speaking assistant that answers
  from real documents, not from model memory.
- **Grounded & cited** — every answer cites the source passage; an anti-hallucination
  guard returns "not in the documents" instead of guessing.
- **Bring your own docs** — paste any text to extend the knowledge base on the fly.
- **Traced in Langfuse** — STT, retrieval, LLM, and TTS spans with latency.

## Stack
Python · FastAPI · Whisper · GPT-4o · OpenAI TTS · embeddings retrieval · Langfuse

Built by **Adel Atya** — adelatya.vercel.app
