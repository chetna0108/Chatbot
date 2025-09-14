"""
FastAPI Chatbot Backend — Gemini LLM Edition (single-file example)

Features:
- /v1/chat: main chat endpoint (RAG + LLM via Google Gemini)
- /v1/embed: add documents to in-memory vector store
- /v1/health: health check
- Rate-limiting (simple token bucket per API key)
- Session-context management (in-memory, with summarization hook)
- Guardrails: allowlist topics + basic prohibited keyword checks + optional moderation
- Pluggable embedder (sentence-transformers) and Gemini as the LLM via google-genai SDK

Environment variables expected (examples):
- GEMINI_API_KEY: (recommended) your Gemini/GenAI API key
- ALLOWED_TOPICS: comma-separated list, e.g. "tech,finance,health" (optional)
- EMBED_MODEL: sentence-transformers model name (optional)

Run:
- pip install -r requirements.txt
  Example requirements.txt:
    fastapi
    uvicorn[standard]
    google-genai
    sentence-transformers
    numpy

- uvicorn fastapi_chatbot_backend:app --host 0.0.0.0 --port 8080 --reload

Notes:
- This file is a starting point. Replace in-memory stores with persistent DBs in production (Pinecone, FAISS, Weaviate).
- The Google GenAI SDK is used via `from google import genai` and the async client `client.aio.models.generate_content`.

"""

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field
from typing import List, Dict, Any, Optional
from datetime import datetime
import os
import asyncio
import time
import uuid
import hashlib

# External SDK for Gemini
try:
    from google import genai
    from google.genai import types
except Exception:
    genai = None
    types = None

# Embedding library (optional)
try:
    from sentence_transformers import SentenceTransformer
    import numpy as np
except Exception:
    SentenceTransformer = None
    np = None

# ------------------- Config & Globals -------------------
APP_NAME = "FastAPI Gemini Chatbot"
MODEL_NAME = os.getenv("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
ALLOWED_TOPICS = [t.strip().lower() for t in os.getenv("ALLOWED_TOPICS", "tech,finance,health").split(",") if t.strip()]
MAX_CONTEXT_MESSAGES = int(os.getenv("MAX_CONTEXT_MESSAGES", "12"))
RETRIEVAL_K = int(os.getenv("RETRIEVAL_K", "5"))
SUMMARY_AFTER_MESSAGES = int(os.getenv("SUMMARY_AFTER_MESSAGES", "30"))
RATE_LIMIT_PER_MIN = int(os.getenv("RATE_LIMIT_PER_MIN", "60"))
GEMINI_MODEL_DEFAULT = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

# Initialize embedder
_embedder = None
if SentenceTransformer is not None:
    try:
        _embedder = SentenceTransformer(MODEL_NAME)
    except Exception:
        _embedder = None

# In-memory stores (demo only)
SESSION_STORE: Dict[str, List[Dict[str, Any]]] = {}
VECTOR_STORE: List[Dict[str, Any]] = []
RATE_LIMIT_STORE: Dict[str, Dict[str, Any]] = {}

# Small prohibited tokens example
PROHIBITED_KEYWORDS = ["bomb", "kill", "suicide", "illegal"]

# ------------------- Pydantic Models -------------------
class ChatRequest(BaseModel):
    session_id: Optional[str] = Field(default_factory=lambda: str(uuid.uuid4()))
    user_id: Optional[str] = None
    message: str
    metadata: Optional[Dict[str, Any]] = None

class ChatResponse(BaseModel):
    session_id: str
    reply: str
    sources: Optional[List[Dict[str, Any]]] = None
    warnings: Optional[List[str]] = None

class EmbedRequest(BaseModel):
    id: Optional[str]
    text: str
    metadata: Optional[Dict[str, Any]] = None

# ------------------- Utilities -------------------

def rate_limit_check(api_key: str):
    now = time.time()
    bucket = RATE_LIMIT_STORE.get(api_key)
    rate_per_sec = RATE_LIMIT_PER_MIN / 60.0
    capacity = RATE_LIMIT_PER_MIN
    if not bucket:
        RATE_LIMIT_STORE[api_key] = {"tokens": capacity - 1, "last": now}
        return True
    elapsed = now - bucket["last"]
    refill_amount = elapsed * rate_per_sec
    bucket["tokens"] = min(capacity, bucket["tokens"] + refill_amount)
    bucket["last"] = now
    if bucket["tokens"] < 1:
        return False
    bucket["tokens"] -= 1
    return True


def simple_text_normalize(s: str) -> str:
    return s.lower().strip()


def contains_prohibited(text: str) -> Optional[str]:
    t = text.lower()
    for kw in PROHIBITED_KEYWORDS:
        if kw in t:
            return kw
    return None

# ------------------- Embeddings & Vector Store -------------------

def embed_text(text: str) -> List[float]:
    if _embedder is not None:
        vec = _embedder.encode([text], show_progress_bar=False)[0]
        return vec.tolist() if hasattr(vec, "tolist") else list(map(float, vec))
    # deterministic pseudo-embedding fallback (for demo only)
    h = hashlib.sha256(text.encode("utf-8")).digest()
    return [b / 255.0 for b in h]


def cosine_sim(a: List[float], b: List[float]) -> float:
    if np is None:
        # fallback: simple dot-like scoring (not normalized)
        return sum(x * y for x, y in zip(a, b))
    a_arr = np.array(a, dtype=float)
    b_arr = np.array(b, dtype=float)
    if np.linalg.norm(a_arr) == 0 or np.linalg.norm(b_arr) == 0:
        return 0.0
    return float(np.dot(a_arr, b_arr) / (np.linalg.norm(a_arr) * np.linalg.norm(b_arr)))


def vector_add(id: str, text: str, metadata: Optional[Dict[str, Any]]=None):
    emb = embed_text(text)
    VECTOR_STORE.append({"id": id or str(uuid.uuid4()), "text": text, "embedding": emb, "metadata": metadata or {}})


def vector_search(query: str, k: int = RETRIEVAL_K) -> List[Dict[str, Any]]:
    if len(VECTOR_STORE) == 0:
        return []
    qv = embed_text(query)
    scored = []
    for item in VECTOR_STORE:
        score = cosine_sim(qv, item["embedding"])
        scored.append((score, item))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [dict(item[1], score=item[0]) for item in scored[:k]]

# ------------------- Gemini (Google GenAI) LLM Client -------------------
class BaseLLMClient:
    async def generate(self, prompt: str, **kwargs) -> str:
        raise NotImplementedError

class GeminiLLMClient(BaseLLMClient):
    def __init__(self, api_key: Optional[str] = None, default_model: str = GEMINI_MODEL_DEFAULT):
        if genai is None:
            raise RuntimeError("google-genai SDK not installed. Install 'google-genai' package.")
        self.client = genai.Client(api_key=api_key) if api_key else genai.Client()
        self.model = default_model

    async def generate(self, prompt: str, max_tokens: int = 512, temperature: float = 0.2) -> str:
        # Use the async client to generate content
        try:
            # config can be expanded as needed
            config = types.GenerateContentConfig(response_modality=[types.ResponseModality.TEXT]) if types is not None else None
            # call async generate_content
            resp = await self.client.aio.models.generate_content(model=self.model, contents=prompt, config=config)
            # response.text contains the text result in GenAI SDK
            return resp.text if hasattr(resp, "text") else str(resp)
        except Exception as e:
            raise RuntimeError(f"Gemini generation failed: {e}")

# instantiate llm client if key present
_llm_client: BaseLLMClient
try:
    _llm_client = GeminiLLMClient(api_key=GEMINI_API_KEY, default_model=GEMINI_MODEL_DEFAULT)
except Exception:
    _llm_client = BaseLLMClient()

# ------------------- Policies & Guardrails -------------------

def is_in_domain(message: str) -> bool:
    if not ALLOWED_TOPICS:
        return True
    t = simple_text_normalize(message)
    for topic in ALLOWED_TOPICS:
        if topic in t:
            return True
    return False

async def moderate_text_optional(text: str) -> Optional[str]:
    # Placeholder for optional moderation; Gemini/Google also offers moderation endpoints.
    return None

# ------------------- Session Management -------------------

def append_session_message(session_id: str, role: str, text: str):
    msgs = SESSION_STORE.get(session_id, [])
    msgs.append({"role": role, "text": text, "ts": datetime.utcnow().isoformat()})
    if len(msgs) > MAX_CONTEXT_MESSAGES * 4:
        msgs = msgs[-MAX_CONTEXT_MESSAGES:]
    SESSION_STORE[session_id] = msgs

async def summarize_session_if_needed(session_id: str):
    msgs = SESSION_STORE.get(session_id, [])
    if len(msgs) < SUMMARY_AFTER_MESSAGES:
        return None
    convo_text = "".join([f"{m['role']}: {m['text']}" for m in msgs])
    prompt = f"Summarize the conversation below in 3 sentences or less, capturing user's goals and key facts:{convo_text}Summary:"
    try:
        summary = await _llm_client.generate(prompt, max_tokens=150)
        SESSION_STORE[session_id] = [{"role": "system", "text": f"Conversation summary: {summary.strip()}", "ts": datetime.utcnow().isoformat()}]
        return summary.strip()
    except Exception:
        return None

# ------------------- FastAPI App -------------------
app = FastAPI(title=APP_NAME)

@app.get("/v1/health")
async def health():
    return {"status": "ok", "time": datetime.utcnow().isoformat()}

@app.post("/v1/embed")
async def add_document(req: EmbedRequest, request: Request):
    api_key = request.headers.get("x-api-key", "anonymous")
    if not rate_limit_check(api_key):
        raise HTTPException(status_code=429, detail="rate limit reached")
    doc_id = req.id or str(uuid.uuid4())
    vector_add(doc_id, req.text, metadata=req.metadata)
    return {"id": doc_id, "stored": True}

@app.post("/v1/chat")
async def chat(req: ChatRequest, request: Request):
    api_key = request.headers.get("x-api-key", "anonymous")
    if not rate_limit_check(api_key):
        raise HTTPException(status_code=429, detail="rate limit reached")

    bad = contains_prohibited(req.message)
    if bad:
        raise HTTPException(status_code=400, detail=f"Request contains prohibited content token: {bad}")
    if not is_in_domain(req.message):
        return JSONResponse(status_code=200, content={"session_id": req.session_id, "reply": "I can only answer questions related to the allowed topics in this assistant.", "warnings": ["out_of_domain"]})

    moderation_warning = await moderate_text_optional(req.message)
    if moderation_warning:
        return JSONResponse(status_code=200, content={"session_id": req.session_id, "reply": "Your message was flagged by moderation and cannot be processed.", "warnings": [moderation_warning]})

    append_session_message(req.session_id, "user", req.message)

    # Retrieval (RAG)
    retrieved = vector_search(req.message, k=RETRIEVAL_K)
    context_snippets = []
    sources = []
    for r in retrieved:
        context_snippets.append(f"- {r['text'][:800]} (score={r.get('score'):.3f})")
        sources.append({"id": r.get("id"), "text": r.get("text")[:500], "score": r.get("score")})

    system_instructions = (
        "You are a helpful assistant restricted to answering in-domain questions only. "
        "If the user asks something outside the allowed domain, politely refuse. "
        "Keep answers concise and avoid giving professional legal/medical/financial advice unless asked for a sourced summary."
    )

    session_msgs = SESSION_STORE.get(req.session_id, [])[-MAX_CONTEXT_MESSAGES:]
    session_context = "".join([f"{m['role']}: {m['text']}" for m in session_msgs])

    prompt_parts = [f"System: {system_instructions}"]
    if session_context:
        prompt_parts.append(f"Recent conversation:{session_context}")
    if context_snippets:
        prompt_parts.append("Relevant documents from the knowledge base:" + "".join(context_snippets))
    prompt_parts.append(f"User: {req.message}")
    prompt_parts.append("Assistant:")
    prompt = "".join(prompt_parts)

    # Call Gemini LLM
    try:
        reply = await _llm_client.generate(prompt, max_tokens=512, temperature=0.1)
    except NotImplementedError:
        reply = "LLM client not configured. Please set GEMINI_API_KEY or provide a custom LLM client."
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    append_session_message(req.session_id, "assistant", reply)
    await summarize_session_if_needed(req.session_id)

    return {"session_id": req.session_id, "reply": reply.strip(), "sources": sources}

# Simple streaming example (demo only)
@app.post("/v1/chat/stream")
async def chat_stream(req: ChatRequest, request: Request):
    api_key = request.headers.get("x-api-key", "anonymous")
    if not rate_limit_check(api_key):
        raise HTTPException(status_code=429, detail="rate limit reached")

    bad = contains_prohibited(req.message)
    if bad:
        raise HTTPException(status_code=400, detail=f"Request contains prohibited content token: {bad}")

    # For production, use Gemini streaming APIs (stream_generate_content / stream methods) to forward chunks.
    # Here we emulate streaming by chunking a non-stream response.
    retrieved = vector_search(req.message, k=RETRIEVAL_K)
    prompt = f"""User: {req.message}
Relevant docs: {[r['id'] for r in retrieved]}
Assistant:"""

    try:
        full_reply = await _llm_client.generate(prompt, max_tokens=512)
    except Exception:
        full_reply = "Streaming demo — LLM not available."

    async def event_generator():
        for i in range(0, len(full_reply), 120):
            chunk = full_reply[i:i+120]
            yield f"""data: {chunk}

"""
            await asyncio.sleep(0.05)
        yield "event: done data: [DONE]"

    return StreamingResponse(event_generator(), media_type="text/event-stream")

# ------------------- CLI Test Runner -------------------
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("fastapi_chatbot_backend:app", host="0.0.0.0", port=8080, reload=True)