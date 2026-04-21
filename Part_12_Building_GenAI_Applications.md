# Part 12: Building GenAI Applications

---

## Lesson 12.1 — GenAI Application Architecture

### Learning Objectives

- Design production-ready GenAI applications.
- Integrate FastAPI with LLM pipelines.
- Build a chatbot API with memory.

### Architecture Overview

```
┌──────────────────────────────────────────────────────┐
│              GenAI Application Stack                  │
│                                                       │
│  ┌──────────┐  ┌──────────┐  ┌────────────────────┐ │
│  │ Frontend  │  │ FastAPI   │  │  LLM Service       │ │
│  │ (React/   │→ │ Backend   │→ │  ┌──────────────┐ │ │
│  │  Next.js) │  │           │  │  │ OpenAI/Gemini│ │ │
│  └──────────┘  │ - Auth     │  │  └──────────────┘ │ │
│                │ - Rate     │  │  ┌──────────────┐ │ │
│                │   Limit    │  │  │ RAG Pipeline │ │ │
│                │ - Sessions │  │  └──────────────┘ │ │
│                │ - Logging  │  │  ┌──────────────┐ │ │
│                └──────────┘  │  │ Agent System │ │ │
│                               │  └──────────────┘ │ │
│                               └────────────────────┘ │
│                                                       │
│  ┌──────────┐  ┌──────────┐  ┌──────────┐           │
│  │  ChromaDB │  │PostgreSQL│  │  Redis    │           │
│  │  (Vectors)│  │  (Data)  │  │  (Cache)  │           │
│  └──────────┘  └──────────┘  └──────────┘           │
└──────────────────────────────────────────────────────┘
```

---

## Lesson 12.2 — FastAPI + LLM Chat API

### Step-by-Step Code

```python
# app/main.py
import os
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from openai import OpenAI

load_dotenv()

app = FastAPI(title="GenAI Chat API", version="1.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

client = OpenAI()

# In-memory session storage (use Redis in production)
sessions: dict[str, list] = {}


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=5000)
    session_id: str = Field(default="default")
    model: str = Field(default="gpt-4o-mini")
    temperature: float = Field(default=0.7, ge=0, le=2)


class ChatResponse(BaseModel):
    response: str
    session_id: str
    tokens_used: int


@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """Send a message and get a response. Session history is maintained."""

    # Get or create session
    if request.session_id not in sessions:
        sessions[request.session_id] = [
            {"role": "system", "content": "You are a helpful AI assistant."},
        ]

    history = sessions[request.session_id]
    history.append({"role": "user", "content": request.message})

    try:
        response = client.chat.completions.create(
            model=request.model,
            messages=history,
            temperature=request.temperature,
            max_tokens=1000,
        )

        assistant_msg = response.choices[0].message.content
        history.append({"role": "assistant", "content": assistant_msg})

        # Keep history manageable (last 20 messages)
        if len(history) > 21:
            sessions[request.session_id] = [history[0]] + history[-20:]

        return ChatResponse(
            response=assistant_msg,
            session_id=request.session_id,
            tokens_used=response.usage.total_tokens,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.delete("/sessions/{session_id}")
async def clear_session(session_id: str):
    """Clear a chat session."""
    sessions.pop(session_id, None)
    return {"message": f"Session '{session_id}' cleared"}


@app.get("/sessions")
async def list_sessions():
    """List all active sessions."""
    return {sid: len(msgs) for sid, msgs in sessions.items()}
```

Run: `uvicorn app.main:app --reload`

---

## Lesson 12.3 — FastAPI + RAG API

### Step-by-Step Code

```python
# app/rag_api.py
import os
from dotenv import load_dotenv
from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel, Field
import chromadb
from chromadb.utils.embedding_functions import OpenAIEmbeddingFunction
from openai import OpenAI

load_dotenv()

app = FastAPI(title="RAG Q&A API", version="1.0")

openai_client = OpenAI()
embedding_fn = OpenAIEmbeddingFunction(
    api_key=os.getenv("OPENAI_API_KEY"),
    model_name="text-embedding-3-small",
)
chroma = chromadb.PersistentClient(path="./rag_api_db")
collection = chroma.get_or_create_collection("documents", embedding_function=embedding_fn)


class QuestionRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    n_context: int = Field(default=5, ge=1, le=20)


class AnswerResponse(BaseModel):
    answer: str
    sources: list[str]
    chunks_used: int


class IngestResponse(BaseModel):
    filename: str
    chunks_created: int


def chunk_text(text: str, size: int = 400) -> list[str]:
    """Simple recursive chunking."""
    if len(text) <= size:
        return [text.strip()] if text.strip() else []
    paragraphs = text.split("\n\n")
    chunks, current = [], ""
    for p in paragraphs:
        if len(current) + len(p) < size:
            current += ("\n\n" + p if current else p)
        else:
            if current.strip():
                chunks.append(current.strip())
            current = p
    if current.strip():
        chunks.append(current.strip())
    return chunks if len(chunks) > 1 else [text[i:i+size].strip() for i in range(0, len(text), size)]


@app.post("/upload", response_model=IngestResponse)
async def upload_document(file: UploadFile = File(...)):
    """Upload a document to the knowledge base."""
    if not file.filename.endswith((".txt", ".md")):
        raise HTTPException(400, "Only .txt and .md files supported")

    content = (await file.read()).decode("utf-8")
    chunks = chunk_text(content)
    base = collection.count()

    collection.add(
        ids=[f"doc-{base + i}" for i in range(len(chunks))],
        documents=chunks,
        metadatas=[{"source": file.filename, "chunk": i} for i in range(len(chunks))],
    )

    return IngestResponse(filename=file.filename, chunks_created=len(chunks))


@app.post("/ask", response_model=AnswerResponse)
async def ask_question(request: QuestionRequest):
    """Ask a question and get an answer from the knowledge base."""
    if collection.count() == 0:
        raise HTTPException(400, "No documents uploaded yet")

    results = collection.query(
        query_texts=[request.question],
        n_results=min(request.n_context, collection.count()),
    )

    context = "\n\n".join([
        f"[{results['metadatas'][0][i]['source']}]: {results['documents'][0][i]}"
        for i in range(len(results['documents'][0]))
    ])

    response = openai_client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": "Answer based on context. Cite sources. If unsure, say so."},
            {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {request.question}"},
        ],
        temperature=0.3,
    )

    sources = list(set(m["source"] for m in results["metadatas"][0]))
    return AnswerResponse(
        answer=response.choices[0].message.content,
        sources=sources,
        chunks_used=len(results["documents"][0]),
    )


@app.get("/documents")
async def list_documents():
    """List all documents in the knowledge base."""
    if collection.count() == 0:
        return {"total_chunks": 0, "sources": []}
    all_docs = collection.get()
    sources = list(set(m["source"] for m in all_docs["metadatas"]))
    return {"total_chunks": collection.count(), "sources": sources}
```

---

## Lesson 12.4 — Streaming API with Server-Sent Events

### Step-by-Step Code

```python
# app/streaming_api.py
import os
from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from openai import OpenAI

load_dotenv()

app = FastAPI(title="Streaming Chat API")
client = OpenAI()


class StreamRequest(BaseModel):
    message: str
    model: str = "gpt-4o-mini"


@app.post("/stream")
async def stream_chat(request: StreamRequest):
    """Stream a chat response using Server-Sent Events."""

    async def event_generator():
        stream = client.chat.completions.create(
            model=request.model,
            messages=[
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": request.message},
            ],
            stream=True,
        )

        for chunk in stream:
            if chunk.choices[0].delta.content:
                content = chunk.choices[0].delta.content
                # SSE format
                yield f"data: {content}\n\n"

        yield "data: [DONE]\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
    )
```

---

## Lesson 12.5 — Deployment Checklist

### Production Requirements

```
# requirements.txt
fastapi==0.115.*
uvicorn[standard]==0.32.*
openai==1.*
chromadb==0.5.*
python-dotenv==1.*
pydantic==2.*
gunicorn==22.*
```

### Dockerfile

```dockerfile
FROM python:3.12-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 8000
CMD ["gunicorn", "app.main:app", "-w", "4", "-k", "uvicorn.workers.UvicornWorker", "--bind", "0.0.0.0:8000"]
```

### Environment Variables

```env
OPENAI_API_KEY=sk-...
GOOGLE_API_KEY=...
ALLOWED_ORIGINS=https://yourdomain.com
MAX_TOKENS=1000
RATE_LIMIT=10  # requests per minute
```

### Security Checklist

- [ ] API keys in environment variables, never in code
- [ ] Rate limiting on all LLM endpoints
- [ ] Input validation (max length, content filtering)
- [ ] Output sanitization (PII redaction)
- [ ] CORS configured for production domains only
- [ ] HTTPS enforced
- [ ] Request logging for debugging and cost monitoring
- [ ] Error handling — never expose internal errors to clients
- [ ] Token budget limits per user/session

---

## Practice Problems — Part 12

### Problem 1 (Easy): Health Check API

**Task:** Add a `/health` endpoint that checks if the OpenAI API is reachable and returns system status.

<details>
<summary><strong>Solution</strong></summary>

```python
from fastapi import FastAPI
from openai import OpenAI
import time

app = FastAPI()
client = OpenAI()

@app.get("/health")
async def health_check():
    start = time.time()
    try:
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": "ping"}],
            max_tokens=5,
        )
        return {
            "status": "healthy",
            "openai": "connected",
            "latency": f"{time.time()-start:.2f}s",
        }
    except Exception as e:
        return {"status": "unhealthy", "openai": "error", "detail": str(e)}
```

</details>

---

### Problem 2 (Easy): Document Upload + Query

**Task:** Create two endpoints: `POST /upload` (accepts text content) and `POST /query` (asks a question). Use ChromaDB for storage.

<details>
<summary><strong>Solution</strong></summary>

```python
from fastapi import FastAPI
from pydantic import BaseModel
import chromadb

app = FastAPI()
chroma = chromadb.Client()
col = chroma.get_or_create_collection("docs")
counter = 0

class UploadReq(BaseModel):
    text: str
    source: str = "manual"

class QueryReq(BaseModel):
    question: str

@app.post("/upload")
async def upload(req: UploadReq):
    global counter
    counter += 1
    col.add(ids=[str(counter)], documents=[req.text], metadatas=[{"source": req.source}])
    return {"id": counter, "stored": True}

@app.post("/query")
async def query(req: QueryReq):
    if col.count() == 0:
        return {"answer": "No documents yet."}
    results = col.query(query_texts=[req.question], n_results=3)
    return {"results": results["documents"][0], "sources": [m["source"] for m in results["metadatas"][0]]}
```

</details>

---

### Problem 3 (Medium): Chat API with Rate Limiting

**Task:** Build a chat endpoint with per-user rate limiting (max 10 requests per minute).

<details>
<summary><strong>Solution</strong></summary>

```python
import time
from collections import defaultdict
from fastapi import FastAPI, HTTPException, Header
from pydantic import BaseModel
from openai import OpenAI

app = FastAPI()
client = OpenAI()

rate_limits: dict[str, list[float]] = defaultdict(list)
LIMIT = 10  # requests per minute

class ChatReq(BaseModel):
    message: str

@app.post("/chat")
async def chat(req: ChatReq, x_user_id: str = Header(default="anonymous")):
    now = time.time()
    # Clean old entries
    rate_limits[x_user_id] = [t for t in rate_limits[x_user_id] if now - t < 60]
    
    if len(rate_limits[x_user_id]) >= LIMIT:
        raise HTTPException(429, f"Rate limit: max {LIMIT} requests/minute")
    
    rate_limits[x_user_id].append(now)
    
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": req.message}],
        max_tokens=300,
    )
    return {"response": response.choices[0].message.content, "remaining": LIMIT - len(rate_limits[x_user_id])}
```

</details>

---

### Problem 4 (Medium): Multi-Model API

**Task:** Create an API that accepts a `model` parameter and routes to OpenAI or Gemini accordingly.

<details>
<summary><strong>Solution</strong></summary>

```python
import os
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from openai import OpenAI
import google.generativeai as genai

load_dotenv()
app = FastAPI()
openai_client = OpenAI()
genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))

class MultiModelReq(BaseModel):
    message: str
    provider: str = "openai"  # "openai" or "gemini"

@app.post("/generate")
async def generate(req: MultiModelReq):
    try:
        if req.provider == "openai":
            resp = openai_client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[{"role": "user", "content": req.message}],
            )
            return {"response": resp.choices[0].message.content, "provider": "openai", "model": "gpt-4o-mini"}
        elif req.provider == "gemini":
            model = genai.GenerativeModel("gemini-2.0-flash")
            resp = model.generate_content(req.message)
            return {"response": resp.text, "provider": "gemini", "model": "gemini-2.0-flash"}
        else:
            raise HTTPException(400, f"Unknown provider: {req.provider}")
    except Exception as e:
        raise HTTPException(500, str(e))
```

</details>

---

### Problem 5 (Real-World): Complete Chat Application Backend

**Task:** Build a production-ready chat backend with: session management, conversation history, model selection, rate limiting, streaming, and a document RAG endpoint.

<details>
<summary><strong>Solution</strong></summary>

```python
import os
import time
import uuid
from collections import defaultdict
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Header, UploadFile, File
from fastapi.responses import StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from openai import OpenAI
import chromadb
from chromadb.utils.embedding_functions import OpenAIEmbeddingFunction

load_dotenv()

app = FastAPI(title="GenAI Chat Platform", version="2.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

client = OpenAI()
embedding_fn = OpenAIEmbeddingFunction(api_key=os.getenv("OPENAI_API_KEY"), model_name="text-embedding-3-small")
chroma = chromadb.PersistentClient(path="./platform_db")
kb = chroma.get_or_create_collection("knowledge", embedding_function=embedding_fn)

sessions: dict[str, list] = {}
rate_limits: dict[str, list] = defaultdict(list)

# --- Models ---
class ChatReq(BaseModel):
    message: str = Field(min_length=1, max_length=5000)
    session_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    stream: bool = False

class RAGReq(BaseModel):
    question: str = Field(min_length=1)

# --- Rate limiting ---
def check_rate(user_id: str, limit: int = 20):
    now = time.time()
    rate_limits[user_id] = [t for t in rate_limits[user_id] if now - t < 60]
    if len(rate_limits[user_id]) >= limit:
        raise HTTPException(429, "Rate limit exceeded")
    rate_limits[user_id].append(now)

# --- Endpoints ---
@app.post("/chat")
async def chat(req: ChatReq, x_user: str = Header(default="anon")):
    check_rate(x_user)
    if req.session_id not in sessions:
        sessions[req.session_id] = [{"role": "system", "content": "You are a helpful AI assistant."}]
    
    sessions[req.session_id].append({"role": "user", "content": req.message})
    
    if req.stream:
        async def stream():
            s = client.chat.completions.create(
                model="gpt-4o-mini", messages=sessions[req.session_id], stream=True
            )
            full = ""
            for chunk in s:
                if chunk.choices[0].delta.content:
                    c = chunk.choices[0].delta.content
                    full += c
                    yield f"data: {c}\n\n"
            sessions[req.session_id].append({"role": "assistant", "content": full})
            yield "data: [DONE]\n\n"
        return StreamingResponse(stream(), media_type="text/event-stream")
    
    resp = client.chat.completions.create(model="gpt-4o-mini", messages=sessions[req.session_id])
    reply = resp.choices[0].message.content
    sessions[req.session_id].append({"role": "assistant", "content": reply})
    return {"response": reply, "session_id": req.session_id, "tokens": resp.usage.total_tokens}

@app.post("/knowledge/upload")
async def upload(file: UploadFile = File(...)):
    text = (await file.read()).decode("utf-8")
    chunks = [text[i:i+400] for i in range(0, len(text), 350)]
    base = kb.count()
    kb.add(
        ids=[f"d-{base+i}" for i in range(len(chunks))],
        documents=chunks,
        metadatas=[{"source": file.filename} for _ in chunks],
    )
    return {"chunks": len(chunks), "source": file.filename}

@app.post("/knowledge/ask")
async def ask(req: RAGReq):
    if kb.count() == 0:
        raise HTTPException(400, "Upload documents first")
    results = kb.query(query_texts=[req.question], n_results=5)
    context = "\n".join(results["documents"][0])
    resp = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": "Answer based on context only."},
            {"role": "user", "content": f"Context:\n{context}\n\nQ: {req.question}"},
        ],
    )
    return {"answer": resp.choices[0].message.content, "sources": list(set(m["source"] for m in results["metadatas"][0]))}

@app.get("/health")
async def health():
    return {"status": "ok", "documents": kb.count(), "sessions": len(sessions)}
```

</details>

---

## Summary — Part 12

| Concept | Key Takeaway |
|---------|-------------|
| **GenAI + FastAPI** | FastAPI is ideal for LLM APIs (async, type-safe, auto-docs) |
| **Session management** | Store conversation history per session ID |
| **RAG API** | Upload → chunk → embed → store; then query → retrieve → generate |
| **Streaming** | Server-Sent Events for real-time token delivery |
| **Rate limiting** | Essential to control costs and prevent abuse |
| **Multi-model** | Route to different providers based on task |
| **Production** | Combine caching + rate limiting + guardrails + monitoring |

**Next:** Part 13 — the **Capstone Project**: Build a complete AI-Powered Document Q&A System!
