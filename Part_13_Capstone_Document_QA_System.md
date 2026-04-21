# Part 13: Capstone Project — AI-Powered Document Q&A System

---

## Overview

This capstone project brings together **everything you've learned** across Parts 1–12 to build a production-ready **AI Document Q&A System**. You'll create a full application where users can:

1. **Upload documents** (text, markdown, PDF)
2. **Ask questions** in natural language
3. **Get AI-generated answers** grounded in their documents
4. **Chat conversationally** with follow-up questions
5. **View source citations** for every answer

This is the same architecture used by tools like ChatPDF, Notion AI, and enterprise knowledge bases.

---

## Architecture

```
┌──────────────────────────────────────────────────────────┐
│               AI Document Q&A System                      │
│                                                           │
│  ┌─────────────────────────────────────────────────────┐ │
│  │ FastAPI Backend                                      │ │
│  │                                                      │ │
│  │  POST /documents/upload   ← Upload files             │ │
│  │  GET  /documents          ← List uploaded docs       │ │
│  │  DELETE /documents/{id}   ← Remove a document        │ │
│  │  POST /ask                ← Ask a question (RAG)     │ │
│  │  POST /chat               ← Conversational Q&A       │ │
│  │  POST /chat/stream        ← Streaming Q&A            │ │
│  │  GET  /health             ← System health check      │ │
│  └─────────────────────────────────────────────────────┘ │
│                                                           │
│  ┌────────────────┐  ┌──────────────┐  ┌──────────────┐ │
│  │ Document       │  │ RAG Pipeline │  │ LLM Service  │ │
│  │ Processor      │  │              │  │              │ │
│  │ - Load files   │→ │ - Chunk      │→ │ - OpenAI     │ │
│  │ - Extract text │  │ - Embed      │  │ - Caching    │ │
│  │ - Validate     │  │ - Retrieve   │  │ - Guardrails │ │
│  └────────────────┘  └──────────────┘  └──────────────┘ │
│                            ↕                              │
│                    ┌──────────────┐                       │
│                    │   ChromaDB   │                       │
│                    │ (Persistent) │                       │
│                    └──────────────┘                       │
└──────────────────────────────────────────────────────────┘
```

---

## Project Structure

```
document_qa/
├── app/
│   ├── __init__.py
│   ├── main.py           # FastAPI application
│   ├── config.py          # Configuration
│   ├── models.py          # Pydantic schemas
│   ├── document_processor.py  # Document loading & chunking
│   ├── rag_engine.py      # RAG pipeline (embed, retrieve, generate)
│   ├── llm_service.py     # LLM wrapper with caching & guardrails
│   └── utils.py           # Helpers
├── tests/
│   └── test_api.py
├── .env
├── requirements.txt
└── README.md
```

---

## Step 1: Configuration

```python
# app/config.py
import os
from dotenv import load_dotenv

load_dotenv()


class Settings:
    """Application configuration."""
    
    # API Keys
    OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "")
    
    # Models
    CHAT_MODEL: str = "gpt-4o-mini"
    EMBEDDING_MODEL: str = "text-embedding-3-small"
    
    # RAG Settings
    CHUNK_SIZE: int = 400
    CHUNK_OVERLAP: int = 50
    MAX_CONTEXT_CHUNKS: int = 5
    
    # ChromaDB
    CHROMA_DB_PATH: str = "./chroma_data"
    COLLECTION_NAME: str = "documents"
    
    # Safety
    MAX_INPUT_LENGTH: int = 5000
    MAX_FILE_SIZE_MB: int = 10
    MAX_TOKENS: int = 1000
    RATE_LIMIT_PER_MIN: int = 20


settings = Settings()
```

---

## Step 2: Pydantic Schemas

```python
# app/models.py
from pydantic import BaseModel, Field
from datetime import datetime


class AskRequest(BaseModel):
    """Request to ask a question."""
    question: str = Field(min_length=1, max_length=5000)
    n_context: int = Field(default=5, ge=1, le=20, description="Number of context chunks")


class AskResponse(BaseModel):
    """Response with answer and sources."""
    answer: str
    sources: list[str]
    chunks_used: int
    confidence: str = "medium"  # low, medium, high


class ChatRequest(BaseModel):
    """Conversational chat request."""
    message: str = Field(min_length=1, max_length=5000)
    session_id: str = Field(default="default")


class ChatResponse(BaseModel):
    """Chat response."""
    response: str
    session_id: str
    sources: list[str]
    tokens_used: int


class DocumentInfo(BaseModel):
    """Information about an uploaded document."""
    id: str
    filename: str
    chunks: int
    uploaded_at: str


class UploadResponse(BaseModel):
    """Response after document upload."""
    filename: str
    chunks_created: int
    document_id: str
    message: str


class HealthResponse(BaseModel):
    """System health status."""
    status: str
    documents: int
    chunks: int
    active_sessions: int
    uptime: str
```

---

## Step 3: Document Processor

```python
# app/document_processor.py
import re
from pathlib import Path


class DocumentProcessor:
    """Load and chunk documents for the RAG pipeline."""

    SUPPORTED_EXTENSIONS = {".txt", ".md", ".py", ".json", ".csv"}

    def __init__(self, chunk_size: int = 400, chunk_overlap: int = 50):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def validate_file(self, filename: str, content: bytes) -> tuple[bool, str]:
        """Validate an uploaded file."""
        ext = Path(filename).suffix.lower()
        if ext not in self.SUPPORTED_EXTENSIONS:
            return False, f"Unsupported file type: {ext}. Supported: {self.SUPPORTED_EXTENSIONS}"
        if len(content) > 10 * 1024 * 1024:  # 10MB
            return False, "File too large (max 10MB)"
        if len(content) == 0:
            return False, "File is empty"
        return True, "Valid"

    def extract_text(self, filename: str, content: bytes) -> str:
        """Extract text content from a file."""
        return content.decode("utf-8", errors="replace")

    def chunk(self, text: str) -> list[str]:
        """Split text into chunks using recursive splitting."""
        if len(text) <= self.chunk_size:
            return [text.strip()] if text.strip() else []

        separators = ["\n\n", "\n", ". ", " "]

        for sep in separators:
            parts = text.split(sep)
            if len(parts) <= 1:
                continue

            chunks = []
            current = ""
            for part in parts:
                candidate = current + (sep if current else "") + part
                if len(candidate) <= self.chunk_size:
                    current = candidate
                else:
                    if current.strip():
                        chunks.append(current.strip())
                    current = part

            if current.strip():
                chunks.append(current.strip())

            if len(chunks) > 1:
                return chunks

        # Fallback: character split
        chunks = []
        for i in range(0, len(text), self.chunk_size - self.chunk_overlap):
            chunk = text[i:i + self.chunk_size].strip()
            if chunk:
                chunks.append(chunk)
        return chunks

    def process(self, filename: str, content: bytes) -> tuple[str, list[str]]:
        """Full pipeline: validate → extract → chunk."""
        valid, msg = self.validate_file(filename, content)
        if not valid:
            raise ValueError(msg)

        text = self.extract_text(filename, content)
        chunks = self.chunk(text)

        if not chunks:
            raise ValueError("No content could be extracted from the file")

        return text, chunks
```

---

## Step 4: RAG Engine

```python
# app/rag_engine.py
import os
from dotenv import load_dotenv
import chromadb
from chromadb.utils.embedding_functions import OpenAIEmbeddingFunction
from openai import OpenAI
from app.config import settings

load_dotenv()


class RAGEngine:
    """RAG pipeline: embed → store → retrieve → generate."""

    def __init__(self):
        self.openai = OpenAI()
        self.embedding_fn = OpenAIEmbeddingFunction(
            api_key=settings.OPENAI_API_KEY,
            model_name=settings.EMBEDDING_MODEL,
        )
        self.chroma = chromadb.PersistentClient(path=settings.CHROMA_DB_PATH)
        self.collection = self.chroma.get_or_create_collection(
            name=settings.COLLECTION_NAME,
            embedding_function=self.embedding_fn,
        )
        self._doc_counter = self.collection.count()

    def add_document(self, chunks: list[str], filename: str, doc_id: str) -> int:
        """Store document chunks in the vector database."""
        ids = [f"{doc_id}-{i}" for i in range(len(chunks))]
        metadatas = [
            {"source": filename, "document_id": doc_id, "chunk_index": i, "total_chunks": len(chunks)}
            for i in range(len(chunks))
        ]

        self.collection.add(ids=ids, documents=chunks, metadatas=metadatas)
        self._doc_counter += len(chunks)
        return len(chunks)

    def delete_document(self, doc_id: str) -> int:
        """Delete all chunks for a document."""
        results = self.collection.get(where={"document_id": doc_id})
        if results["ids"]:
            self.collection.delete(ids=results["ids"])
        return len(results["ids"])

    def retrieve(self, query: str, n_results: int = 5) -> list[dict]:
        """Find relevant chunks for a query."""
        if self.collection.count() == 0:
            return []

        n = min(n_results, self.collection.count())
        results = self.collection.query(query_texts=[query], n_results=n)

        retrieved = []
        for i in range(len(results["documents"][0])):
            retrieved.append({
                "text": results["documents"][0][i],
                "source": results["metadatas"][0][i]["source"],
                "distance": results["distances"][0][i],
                "chunk_index": results["metadatas"][0][i]["chunk_index"],
            })
        return retrieved

    def generate_answer(
        self,
        question: str,
        context_chunks: list[dict],
        chat_history: list[dict] = None,
    ) -> dict:
        """Generate an answer from retrieved context."""
        if not context_chunks:
            return {
                "answer": "I don't have any documents to answer from. Please upload documents first.",
                "sources": [],
                "confidence": "low",
            }

        # Build context string
        context_parts = []
        sources = set()
        for chunk in context_chunks:
            context_parts.append(f"[{chunk['source']}]: {chunk['text']}")
            sources.add(chunk["source"])

        context = "\n\n---\n\n".join(context_parts)

        # Build messages
        messages = [
            {
                "role": "system",
                "content": (
                    "You are a knowledgeable document assistant. Answer questions "
                    "based ONLY on the provided context. Be accurate and helpful.\n\n"
                    "Rules:\n"
                    "1. Only use information from the context\n"
                    "2. Cite sources using [source name] format\n"
                    "3. If the context doesn't contain the answer, say so clearly\n"
                    "4. Be concise but thorough\n"
                    "5. If you're unsure, express your uncertainty"
                ),
            },
        ]

        # Add chat history if present
        if chat_history:
            messages.extend(chat_history[-10:])  # Last 10 messages

        messages.append({
            "role": "user",
            "content": f"Context:\n{context}\n\n---\n\nQuestion: {question}",
        })

        response = self.openai.chat.completions.create(
            model=settings.CHAT_MODEL,
            messages=messages,
            temperature=0.3,
            max_tokens=settings.MAX_TOKENS,
        )

        answer = response.choices[0].message.content

        # Estimate confidence based on distances
        avg_distance = sum(c["distance"] for c in context_chunks) / len(context_chunks)
        if avg_distance < 0.5:
            confidence = "high"
        elif avg_distance < 1.0:
            confidence = "medium"
        else:
            confidence = "low"

        return {
            "answer": answer,
            "sources": list(sources),
            "confidence": confidence,
            "tokens_used": response.usage.total_tokens,
        }

    def ask(self, question: str, n_context: int = 5, chat_history: list = None) -> dict:
        """Full RAG pipeline: retrieve → generate."""
        chunks = self.retrieve(question, n_results=n_context)
        return self.generate_answer(question, chunks, chat_history)

    @property
    def stats(self) -> dict:
        """Get collection statistics."""
        if self.collection.count() == 0:
            return {"total_chunks": 0, "sources": []}
        all_data = self.collection.get()
        sources = list(set(m["source"] for m in all_data["metadatas"]))
        return {"total_chunks": self.collection.count(), "sources": sources}
```

---

## Step 5: Main Application

```python
# app/main.py
import os
import time
import uuid
from datetime import datetime
from collections import defaultdict
from dotenv import load_dotenv
from fastapi import FastAPI, UploadFile, File, HTTPException, Header
from fastapi.responses import StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from openai import OpenAI

from app.config import settings
from app.models import (
    AskRequest, AskResponse,
    ChatRequest, ChatResponse,
    DocumentInfo, UploadResponse,
    HealthResponse,
)
from app.document_processor import DocumentProcessor
from app.rag_engine import RAGEngine

load_dotenv()

# ── App Setup ──

app = FastAPI(
    title="AI Document Q&A System",
    description="Upload documents and ask questions — powered by RAG",
    version="1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Services ──

processor = DocumentProcessor(
    chunk_size=settings.CHUNK_SIZE,
    chunk_overlap=settings.CHUNK_OVERLAP,
)
rag = RAGEngine()
openai_client = OpenAI()

# ── State ──

sessions: dict[str, list] = {}
documents: dict[str, DocumentInfo] = {}
rate_limits: dict[str, list] = defaultdict(list)
start_time = time.time()


# ── Helpers ──

def check_rate_limit(user_id: str):
    now = time.time()
    rate_limits[user_id] = [t for t in rate_limits[user_id] if now - t < 60]
    if len(rate_limits[user_id]) >= settings.RATE_LIMIT_PER_MIN:
        raise HTTPException(429, "Rate limit exceeded. Try again in a minute.")
    rate_limits[user_id].append(now)


# ── Document Endpoints ──

@app.post("/documents/upload", response_model=UploadResponse)
async def upload_document(file: UploadFile = File(...)):
    """Upload a document to the knowledge base."""
    content = await file.read()
    
    try:
        text, chunks = processor.process(file.filename, content)
    except ValueError as e:
        raise HTTPException(400, str(e))

    doc_id = str(uuid.uuid4())[:8]
    n_stored = rag.add_document(chunks, file.filename, doc_id)

    documents[doc_id] = DocumentInfo(
        id=doc_id,
        filename=file.filename,
        chunks=n_stored,
        uploaded_at=datetime.now().isoformat(),
    )

    return UploadResponse(
        filename=file.filename,
        chunks_created=n_stored,
        document_id=doc_id,
        message=f"Successfully processed '{file.filename}' into {n_stored} chunks",
    )


@app.get("/documents", response_model=list[DocumentInfo])
async def list_documents():
    """List all uploaded documents."""
    return list(documents.values())


@app.delete("/documents/{doc_id}")
async def delete_document(doc_id: str):
    """Delete a document and its chunks."""
    if doc_id not in documents:
        raise HTTPException(404, "Document not found")
    
    n_deleted = rag.delete_document(doc_id)
    del documents[doc_id]
    return {"message": f"Deleted {n_deleted} chunks", "document_id": doc_id}


# ── Q&A Endpoints ──

@app.post("/ask", response_model=AskResponse)
async def ask_question(
    request: AskRequest,
    x_user_id: str = Header(default="anonymous"),
):
    """Ask a single question (stateless RAG)."""
    check_rate_limit(x_user_id)

    result = rag.ask(request.question, n_context=request.n_context)

    return AskResponse(
        answer=result["answer"],
        sources=result["sources"],
        chunks_used=request.n_context,
        confidence=result["confidence"],
    )


@app.post("/chat", response_model=ChatResponse)
async def chat(
    request: ChatRequest,
    x_user_id: str = Header(default="anonymous"),
):
    """Conversational Q&A with session memory."""
    check_rate_limit(x_user_id)

    # Get or create session
    if request.session_id not in sessions:
        sessions[request.session_id] = []

    history = sessions[request.session_id]

    # Use RAG with conversation history
    result = rag.ask(
        request.message,
        n_context=settings.MAX_CONTEXT_CHUNKS,
        chat_history=history,
    )

    # Update history
    history.append({"role": "user", "content": request.message})
    history.append({"role": "assistant", "content": result["answer"]})

    # Trim history
    if len(history) > 20:
        sessions[request.session_id] = history[-20:]

    return ChatResponse(
        response=result["answer"],
        session_id=request.session_id,
        sources=result["sources"],
        tokens_used=result.get("tokens_used", 0),
    )


@app.post("/chat/stream")
async def stream_chat(
    request: ChatRequest,
    x_user_id: str = Header(default="anonymous"),
):
    """Streaming conversational Q&A."""
    check_rate_limit(x_user_id)

    # Retrieve context
    chunks = rag.retrieve(request.message, n_results=settings.MAX_CONTEXT_CHUNKS)
    context = "\n\n".join([f"[{c['source']}]: {c['text']}" for c in chunks])

    history = sessions.get(request.session_id, [])

    messages = [
        {"role": "system", "content": "Answer based on the context. Cite sources."},
        *history[-10:],
        {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {request.message}"},
    ]

    async def event_stream():
        stream = openai_client.chat.completions.create(
            model=settings.CHAT_MODEL,
            messages=messages,
            stream=True,
            max_tokens=settings.MAX_TOKENS,
        )

        full_response = ""
        for chunk in stream:
            if chunk.choices[0].delta.content:
                content = chunk.choices[0].delta.content
                full_response += content
                yield f"data: {content}\n\n"

        # Save to history
        if request.session_id not in sessions:
            sessions[request.session_id] = []
        sessions[request.session_id].append({"role": "user", "content": request.message})
        sessions[request.session_id].append({"role": "assistant", "content": full_response})

        yield "data: [DONE]\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")


# ── Session Management ──

@app.delete("/sessions/{session_id}")
async def clear_session(session_id: str):
    """Clear chat history for a session."""
    sessions.pop(session_id, None)
    return {"message": f"Session '{session_id}' cleared"}


@app.get("/sessions")
async def list_sessions():
    """List active sessions."""
    return {sid: len(msgs) for sid, msgs in sessions.items()}


# ── Health ──

@app.get("/health", response_model=HealthResponse)
async def health_check():
    """System health and stats."""
    uptime = time.time() - start_time
    hours = int(uptime // 3600)
    minutes = int((uptime % 3600) // 60)

    stats = rag.stats
    return HealthResponse(
        status="healthy",
        documents=len(documents),
        chunks=stats["total_chunks"],
        active_sessions=len(sessions),
        uptime=f"{hours}h {minutes}m",
    )
```

---

## Step 6: Requirements and Configuration

```
# requirements.txt
fastapi==0.115.*
uvicorn[standard]==0.32.*
openai==1.*
chromadb==0.5.*
python-dotenv==1.*
pydantic==2.*
```

```
# .env
OPENAI_API_KEY=sk-your-key-here
```

```python
# app/__init__.py
# (empty file - makes app a Python package)
```

---

## Step 7: Running the Application

```bash
# Install dependencies
pip install -r requirements.txt

# Run the application
uvicorn app.main:app --reload --port 8000
```

Visit `http://localhost:8000/docs` for the interactive API documentation.

---

## Step 8: Testing with cURL

```bash
# 1. Check health
curl http://localhost:8000/health

# 2. Upload a document
curl -X POST http://localhost:8000/documents/upload \
  -F "file=@document.txt"

# 3. List documents
curl http://localhost:8000/documents

# 4. Ask a question
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What is this document about?"}'

# 5. Chat (with session)
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "Summarize the document", "session_id": "user-1"}'

# 6. Follow-up question
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "Tell me more about that", "session_id": "user-1"}'
```

---

## Step 9: Testing with Python

```python
# tests/test_api.py
import requests

BASE = "http://localhost:8000"

# Health check
r = requests.get(f"{BASE}/health")
print(f"Health: {r.json()}")

# Upload a test document
test_content = """
Python is a high-level programming language created by Guido van Rossum in 1991.
It emphasizes readability and has a comprehensive standard library.
Python supports multiple paradigms including OOP and functional programming.
FastAPI is a modern Python web framework that uses type hints for validation.
SQLAlchemy is the most popular ORM for Python database operations.
"""

with open("test_doc.txt", "w") as f:
    f.write(test_content)

r = requests.post(f"{BASE}/documents/upload", files={"file": open("test_doc.txt", "rb")})
print(f"Upload: {r.json()}")

# Ask a question
r = requests.post(f"{BASE}/ask", json={"question": "Who created Python?"})
print(f"Answer: {r.json()['answer']}")
print(f"Sources: {r.json()['sources']}")

# Chat conversation
r = requests.post(f"{BASE}/chat", json={"message": "What is Python?", "session_id": "test"})
print(f"\nChat 1: {r.json()['response']}")

r = requests.post(f"{BASE}/chat", json={"message": "What frameworks use it?", "session_id": "test"})
print(f"Chat 2: {r.json()['response']}")
```

---

## Extensions and Next Steps

Once the base system works, here are ways to extend it:

### 1. PDF Support
```bash
pip install pypdf
```
Add PDF extraction in `DocumentProcessor.extract_text()`.

### 2. Web Page Ingestion
```bash
pip install beautifulsoup4
```
Add a `POST /documents/url` endpoint that scrapes and ingests web pages.

### 3. User Authentication
Add JWT-based authentication with per-user document collections.

### 4. Frontend
Build a React or Next.js frontend with:
- File upload dropzone
- Chat interface with streaming
- Document management sidebar
- Source citation links

### 5. Advanced RAG
- Implement query expansion (Part 6)
- Add re-ranking with an LLM judge
- Use HyDE for better retrieval
- Add metadata filtering

### 6. Multi-Model Support
Route to different models based on query complexity.

### 7. Export/Analytics
- Export chat history
- Track most-asked questions
- Usage analytics dashboard

---

## Summary — Part 13 (Capstone)

| Component | What You Built | Parts Used |
|-----------|---------------|------------|
| **Document Processing** | Load, validate, chunk files | Parts 5-6 |
| **Vector Storage** | ChromaDB for embeddings | Part 5 |
| **RAG Pipeline** | Retrieve → augment → generate | Part 6 |
| **LLM Integration** | OpenAI API with guardrails | Parts 1, 3, 11 |
| **Conversational AI** | Session-based chat with memory | Parts 7-8 |
| **API Layer** | FastAPI with validation, rate limiting | Part 12 |
| **Streaming** | Server-Sent Events for real-time responses | Parts 3, 12 |
| **Production Patterns** | Caching, error handling, input validation | Part 11 |

---

## 🎓 Congratulations!

You've completed the **GenAI Python Libraries Tutorial**! Here's what you can now build:

| Skill | Level |
|-------|-------|
| Prompt engineering | ⭐⭐⭐⭐⭐ |
| OpenAI & Gemini APIs | ⭐⭐⭐⭐⭐ |
| Embeddings & vector search | ⭐⭐⭐⭐ |
| RAG systems | ⭐⭐⭐⭐⭐ |
| LangChain | ⭐⭐⭐⭐ |
| AI agents | ⭐⭐⭐⭐ |
| Hugging Face / local models | ⭐⭐⭐ |
| Production GenAI apps | ⭐⭐⭐⭐ |

**You're now equipped to build real-world GenAI applications.** 🚀
