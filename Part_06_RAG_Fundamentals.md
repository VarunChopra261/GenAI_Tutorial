# Part 6: RAG (Retrieval-Augmented Generation) Fundamentals

---

## Lesson 6.1 — What Is RAG and Why It Matters

### Learning Objectives

- Understand RAG architecture and when to use it.
- Know the complete RAG pipeline.
- Compare RAG vs fine-tuning.

### Concept Explanation

**RAG (Retrieval-Augmented Generation)** is a technique that combines a retrieval system (finding relevant documents) with a generation system (LLM) to produce answers grounded in real data.

#### The Problem RAG Solves

LLMs have two major limitations:

1. **Knowledge cutoff** — They don't know about events after their training date.
2. **No private data** — They can't access your company's documents, databases, or proprietary information.

RAG fixes both by retrieving relevant information at query time and injecting it into the LLM's prompt.

```
                    ┌─────────────────────────────────────┐
                    │         RAG Pipeline                  │
                    │                                       │
  User Question ──→ │  1. RETRIEVE relevant documents       │
                    │     (from vector database)             │
                    │                                       │
                    │  2. AUGMENT the prompt with context    │
                    │     (inject docs into the prompt)      │
                    │                                       │
                    │  3. GENERATE an answer                 │
                    │     (LLM answers using the context)    │
                    │                                       │
                    └────────────────────────────── Answer ──┘
```

#### RAG vs Fine-Tuning

| | RAG | Fine-Tuning |
|---|---|---|
| **What** | Retrieve info at query time | Train model on your data |
| **Cost** | Low (just API calls) | High (training compute) |
| **Data freshness** | Always up-to-date | Frozen at training time |
| **Setup time** | Hours | Days/weeks |
| **Best for** | Q&A over documents, search | Specific style/format, domain expertise |
| **Accuracy** | High (shows sources) | Varies (can hallucinate) |

> **Rule of thumb:** Start with RAG. Only fine-tune if RAG doesn't give good enough results for style/format.

---

## Lesson 6.2 — Document Loading

### Learning Objectives

- Load documents from various sources.
- Handle text, PDF, web pages, and Markdown.

#### Dependency: pypdf

| | |
|---|---|
| **Purpose** | Extract text from PDF files |
| **Installation** | `pip install pypdf` |

```bash
pip install pypdf requests beautifulsoup4
```

### Step-by-Step Code

```python
# document_loaders.py
import os
import requests
from pathlib import Path


class DocumentLoader:
    """Load documents from various sources."""

    @staticmethod
    def load_text(file_path: str) -> str:
        """Load a plain text file."""
        return Path(file_path).read_text(encoding="utf-8")

    @staticmethod
    def load_pdf(file_path: str) -> str:
        """Extract text from a PDF file."""
        from pypdf import PdfReader

        reader = PdfReader(file_path)
        text = ""
        for page in reader.pages:
            text += page.extract_text() + "\n"
        return text.strip()

    @staticmethod
    def load_markdown(file_path: str) -> str:
        """Load a Markdown file as plain text."""
        return Path(file_path).read_text(encoding="utf-8")

    @staticmethod
    def load_web_page(url: str) -> str:
        """Extract main text content from a web page."""
        from bs4 import BeautifulSoup

        response = requests.get(url, timeout=10)
        response.raise_for_status()

        soup = BeautifulSoup(response.text, "html.parser")

        # Remove script and style elements
        for script in soup(["script", "style", "nav", "footer", "header"]):
            script.decompose()

        text = soup.get_text(separator="\n", strip=True)

        # Clean up multiple newlines
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        return "\n".join(lines)

    @staticmethod
    def load_directory(dir_path: str, extensions: list[str] = None) -> list[dict]:
        """Load all matching files from a directory."""
        if extensions is None:
            extensions = [".txt", ".md", ".pdf"]

        documents = []
        dir_path = Path(dir_path)

        for file in dir_path.rglob("*"):
            if file.suffix.lower() in extensions:
                try:
                    if file.suffix.lower() == ".pdf":
                        content = DocumentLoader.load_pdf(str(file))
                    else:
                        content = file.read_text(encoding="utf-8")

                    documents.append({
                        "content": content,
                        "source": str(file),
                        "filename": file.name,
                        "type": file.suffix.lower(),
                    })
                except Exception as e:
                    print(f"⚠️ Error loading {file}: {e}")

        return documents


# Usage
loader = DocumentLoader()

# Load a text file
# text = loader.load_text("document.txt")

# Load a web page
# web_text = loader.load_web_page("https://docs.python.org/3/tutorial/introduction.html")
# print(web_text[:500])
```

---

## Lesson 6.3 — Chunking Strategies

### Learning Objectives

- Understand why chunking matters.
- Implement fixed-size, overlap, paragraph, and recursive chunking.
- Choose the right strategy for your use case.

### Concept Explanation

LLMs have limited context windows, and embeddings work best on focused chunks of text. Chunking splits large documents into smaller, meaningful pieces.

#### Why Not Just Embed the Whole Document?

```
❌ Whole document:
   "Python is great... [50 pages later] ...and that's how Docker works."
   → Embedding captures a diluted average of ALL topics

✅ Chunks:
   Chunk 1: "Python is a high-level language..." → focused Python embedding
   Chunk 2: "Docker containers package apps..."   → focused Docker embedding
   → Each chunk has a precise, useful embedding
```

### Step-by-Step Code

```python
# chunking.py


class TextChunker:
    """Various text chunking strategies for RAG pipelines."""

    @staticmethod
    def fixed_size(text: str, chunk_size: int = 500, overlap: int = 50) -> list[str]:
        """
        Split text into fixed-size character chunks with overlap.

        Overlap ensures sentences aren't cut in half — the end of one chunk
        overlaps with the start of the next.
        """
        chunks = []
        start = 0
        while start < len(text):
            end = start + chunk_size
            chunk = text[start:end]
            chunks.append(chunk.strip())
            start += chunk_size - overlap
        return [c for c in chunks if c]  # Remove empty chunks

    @staticmethod
    def by_paragraph(text: str, min_length: int = 100) -> list[str]:
        """
        Split text by paragraphs (double newline).
        Merge short paragraphs with the next one.
        """
        paragraphs = text.split("\n\n")
        chunks = []
        current = ""

        for para in paragraphs:
            para = para.strip()
            if not para:
                continue

            current += ("\n\n" if current else "") + para

            if len(current) >= min_length:
                chunks.append(current)
                current = ""

        if current:
            chunks.append(current)

        return chunks

    @staticmethod
    def recursive(
        text: str,
        chunk_size: int = 500,
        separators: list[str] = None,
    ) -> list[str]:
        """
        Recursively split text using progressively smaller separators.
        Tries to keep semantically meaningful units together.

        This is the most popular strategy (used by LangChain's default splitter).
        """
        if separators is None:
            separators = ["\n\n", "\n", ". ", " ", ""]

        chunks = []

        # Base case: text fits in chunk
        if len(text) <= chunk_size:
            return [text.strip()] if text.strip() else []

        # Try each separator, starting with the largest
        sep = separators[0]
        remaining_separators = separators[1:]

        parts = text.split(sep) if sep else list(text)

        current_chunk = ""
        for part in parts:
            test = current_chunk + (sep if current_chunk else "") + part

            if len(test) <= chunk_size:
                current_chunk = test
            else:
                if current_chunk:
                    chunks.append(current_chunk.strip())
                # If this single part is too big, recurse with smaller separator
                if len(part) > chunk_size and remaining_separators:
                    sub_chunks = TextChunker.recursive(
                        part, chunk_size, remaining_separators
                    )
                    chunks.extend(sub_chunks)
                else:
                    current_chunk = part

        if current_chunk.strip():
            chunks.append(current_chunk.strip())

        return chunks

    @staticmethod
    def by_sentence(text: str, sentences_per_chunk: int = 5, overlap: int = 1) -> list[str]:
        """Split text into chunks of N sentences with sentence overlap."""
        import re
        # Split on sentence boundaries
        sentences = re.split(r'(?<=[.!?])\s+', text)
        sentences = [s.strip() for s in sentences if s.strip()]

        chunks = []
        start = 0
        while start < len(sentences):
            end = min(start + sentences_per_chunk, len(sentences))
            chunk = " ".join(sentences[start:end])
            chunks.append(chunk)
            start += sentences_per_chunk - overlap

        return chunks


# ── Demo ──

sample_text = """
Python is a high-level, interpreted programming language. It was created by Guido van Rossum and first released in 1991. Python's design philosophy emphasizes code readability with the use of significant indentation.

Python is dynamically typed and garbage-collected. It supports multiple programming paradigms, including structured, object-oriented, and functional programming. Python is often described as a "batteries included" language due to its comprehensive standard library.

Machine learning is a subset of artificial intelligence. It focuses on building systems that learn from data. Common algorithms include linear regression, decision trees, and neural networks. Deep learning is a further subset that uses neural networks with many layers.

Docker is a platform for developing, shipping, and running applications in containers. Containers are lightweight and share the host OS kernel. A Dockerfile defines the steps to build a container image. docker-compose is used to manage multi-container applications.
"""

print("=== Fixed Size (200 chars, 30 overlap) ===")
for i, chunk in enumerate(TextChunker.fixed_size(sample_text, 200, 30)):
    print(f"  Chunk {i+1} ({len(chunk)} chars): {chunk[:60]}...")

print("\n=== By Paragraph ===")
for i, chunk in enumerate(TextChunker.by_paragraph(sample_text, min_length=50)):
    print(f"  Chunk {i+1} ({len(chunk)} chars): {chunk[:60]}...")

print("\n=== Recursive (300 chars) ===")
for i, chunk in enumerate(TextChunker.recursive(sample_text, 300)):
    print(f"  Chunk {i+1} ({len(chunk)} chars): {chunk[:60]}...")

print("\n=== By Sentence (3 per chunk) ===")
for i, chunk in enumerate(TextChunker.by_sentence(sample_text, 3, 1)):
    print(f"  Chunk {i+1} ({len(chunk)} chars): {chunk[:60]}...")
```

#### Chunking Strategy Comparison

| Strategy | How It Splits | Best For |
|----------|-------------|----------|
| **Fixed-size** | Every N characters | Simple, uniform chunks |
| **Paragraph** | By `\n\n` | Well-structured documents |
| **Recursive** | Largest separator first | General purpose (recommended) |
| **Sentence** | By sentence count | When precision matters |
| **Semantic** | By topic change | Research-grade systems |

#### Choosing Chunk Size

| Chunk Size | Pros | Cons |
|-----------|------|------|
| **100-200 chars** | Very precise retrieval | May lose context |
| **300-500 chars** | Good balance (recommended) | — |
| **500-1000 chars** | More context per chunk | Less precise retrieval |
| **1000+ chars** | Full context | Embedding quality degrades |

---

## Lesson 6.4 — Building a Complete RAG Pipeline

### Learning Objectives

- Build an end-to-end RAG system from scratch.
- Implement the full ingestion → retrieval → generation flow.
- Handle source citations.

### Step-by-Step Code

```python
# rag_pipeline.py
import os
from pathlib import Path
from dotenv import load_dotenv
import chromadb
from chromadb.utils.embedding_functions import OpenAIEmbeddingFunction
from openai import OpenAI

load_dotenv()


class RAGPipeline:
    """
    A complete Retrieval-Augmented Generation pipeline.

    Pipeline:
    1. INGEST: Load documents → chunk → embed → store in vector DB
    2. RETRIEVE: Query → find relevant chunks
    3. GENERATE: Chunks + question → LLM → grounded answer
    """

    def __init__(self, collection_name: str = "rag_docs", db_path: str = "./rag_db"):
        self.openai = OpenAI()

        self.embedding_fn = OpenAIEmbeddingFunction(
            api_key=os.getenv("OPENAI_API_KEY"),
            model_name="text-embedding-3-small",
        )

        self.chroma = chromadb.PersistentClient(path=db_path)
        self.collection = self.chroma.get_or_create_collection(
            name=collection_name,
            embedding_function=self.embedding_fn,
        )

    # ─────────────────────────────────────────────
    # STEP 1: INGEST
    # ─────────────────────────────────────────────

    def ingest_text(self, text: str, source: str = "manual", chunk_size: int = 500, overlap: int = 50):
        """Chunk and store a text document."""
        chunks = self._chunk_text(text, chunk_size, overlap)

        ids = [f"{source}-chunk-{i}" for i in range(len(chunks))]
        metadatas = [{"source": source, "chunk_index": i, "total_chunks": len(chunks)} for i in range(len(chunks))]

        self.collection.upsert(ids=ids, documents=chunks, metadatas=metadatas)
        print(f"✅ Ingested '{source}': {len(chunks)} chunks")

    def ingest_file(self, file_path: str, chunk_size: int = 500):
        """Load and ingest a file."""
        path = Path(file_path)
        text = path.read_text(encoding="utf-8")
        self.ingest_text(text, source=path.name, chunk_size=chunk_size)

    def _chunk_text(self, text: str, chunk_size: int, overlap: int) -> list[str]:
        """Recursive text chunking."""
        separators = ["\n\n", "\n", ". ", " "]

        if len(text) <= chunk_size:
            return [text.strip()] if text.strip() else []

        for sep in separators:
            parts = text.split(sep)
            if len(parts) > 1:
                chunks = []
                current = ""
                for part in parts:
                    test = current + (sep if current else "") + part
                    if len(test) <= chunk_size:
                        current = test
                    else:
                        if current.strip():
                            chunks.append(current.strip())
                        current = part
                if current.strip():
                    chunks.append(current.strip())
                return chunks

        # Fallback: character-level split
        chunks = []
        for i in range(0, len(text), chunk_size - overlap):
            chunks.append(text[i:i + chunk_size].strip())
        return [c for c in chunks if c]

    # ─────────────────────────────────────────────
    # STEP 2: RETRIEVE
    # ─────────────────────────────────────────────

    def retrieve(self, query: str, n_results: int = 5) -> list[dict]:
        """Find the most relevant chunks for a query."""
        results = self.collection.query(query_texts=[query], n_results=n_results)

        retrieved = []
        for i in range(len(results["documents"][0])):
            retrieved.append({
                "text": results["documents"][0][i],
                "source": results["metadatas"][0][i]["source"],
                "distance": results["distances"][0][i],
            })
        return retrieved

    # ─────────────────────────────────────────────
    # STEP 3: GENERATE
    # ─────────────────────────────────────────────

    def ask(self, question: str, n_context: int = 5, show_sources: bool = True) -> str:
        """Answer a question using RAG."""
        # Retrieve relevant chunks
        relevant = self.retrieve(question, n_results=n_context)

        if not relevant:
            return "I don't have any information to answer that question."

        # Build context string with source labels
        context_parts = []
        sources = set()
        for i, chunk in enumerate(relevant):
            context_parts.append(f"[Source: {chunk['source']}]\n{chunk['text']}")
            sources.add(chunk["source"])

        context = "\n\n---\n\n".join(context_parts)

        # Generate answer
        response = self.openai.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a knowledgeable assistant. Answer questions based on the "
                        "provided context. Be accurate and cite your sources. If the context "
                        "doesn't contain enough information, say so. Don't make up information."
                    ),
                },
                {
                    "role": "user",
                    "content": f"Context:\n{context}\n\n---\n\nQuestion: {question}",
                },
            ],
            temperature=0.3,
            max_tokens=500,
        )

        answer = response.choices[0].message.content

        if show_sources:
            answer += f"\n\n📚 Sources: {', '.join(sources)}"

        return answer

    @property
    def stats(self) -> dict:
        return {
            "total_chunks": self.collection.count(),
            "collection": self.collection.name,
        }


# ── Usage ──

rag = RAGPipeline()

# Ingest some documents
if rag.stats["total_chunks"] == 0:
    rag.ingest_text(
        """
        FastAPI is a modern, fast (high-performance) web framework for building APIs with Python 3.7+
        based on standard Python type hints. It is one of the fastest Python frameworks available.
        
        Key features include automatic interactive API documentation, automatic request validation
        using Pydantic, dependency injection system, OAuth2 with JWT authentication support, and
        WebSocket support. FastAPI is built on top of Starlette for web handling and Pydantic for
        data validation.
        
        To install FastAPI, run: pip install fastapi uvicorn. Create a simple app with
        app = FastAPI() and define endpoints using decorators like @app.get("/").
        
        FastAPI supports path parameters, query parameters, and request bodies automatically
        validated through Pydantic models. It generates OpenAPI and JSON Schema documentation
        automatically.
        """,
        source="fastapi-guide.md",
    )

    rag.ingest_text(
        """
        SQLAlchemy is the Python SQL toolkit and Object-Relational Mapping (ORM) library.
        It provides a full suite of well-known enterprise-level persistence patterns.
        
        The two main components are the Core (SQL expression language) and the ORM.
        The ORM maps Python classes to database tables and instances to rows.
        
        To use SQLAlchemy with FastAPI, create a database engine, define a SessionLocal,
        and use dependency injection to provide database sessions to your endpoints.
        Models are defined as Python classes that inherit from a declarative base.
        
        Common patterns include creating CRUD operations as separate functions,
        using Pydantic schemas for request/response validation, and Alembic for
        database migrations.
        """,
        source="sqlalchemy-guide.md",
    )

print(f"📊 {rag.stats}")

# Ask questions
questions = [
    "How do I install FastAPI?",
    "What is SQLAlchemy ORM?",
    "How do FastAPI and SQLAlchemy work together?",
]

for q in questions:
    print(f"\n❓ {q}")
    print(f"💬 {rag.ask(q)}")
    print()
```

---

## Lesson 6.5 — RAG Evaluation and Optimization

### Learning Objectives

- Evaluate RAG quality.
- Optimize retrieval and generation.
- Common pitfalls and solutions.

### Concept Explanation

#### RAG Quality Metrics

| Metric | What It Measures | How to Check |
|--------|-----------------|-------------|
| **Retrieval precision** | Are the retrieved chunks relevant? | Manual review of top-k results |
| **Retrieval recall** | Do you retrieve ALL relevant chunks? | Check if the answer exists in retrieved context |
| **Answer faithfulness** | Is the answer grounded in the context? | Compare answer claims to source text |
| **Answer relevance** | Does the answer actually address the question? | Human judgment |

#### Common RAG Problems and Fixes

| Problem | Symptom | Fix |
|---------|---------|-----|
| Chunks too small | Missing context | Increase chunk size or overlap |
| Chunks too large | Irrelevant content retrieved | Decrease chunk size |
| Wrong chunks retrieved | Answers are off-topic | Better embeddings, re-rank results |
| Hallucination | Answer includes info not in context | Stronger system prompt, lower temperature |
| No answer found | "I don't know" when answer exists | Increase n_results, check ingestion |

### Step-by-Step Code

```python
# rag_evaluation.py
import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI()


def evaluate_rag_answer(question: str, context: str, answer: str) -> dict:
    """
    Use an LLM to evaluate a RAG answer on multiple dimensions.
    """
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a RAG evaluation expert. Given a question, the retrieved context, "
                    "and the generated answer, evaluate on these dimensions:\n"
                    "1. faithfulness (1-5): Is the answer grounded in the context?\n"
                    "2. relevance (1-5): Does the answer address the question?\n"
                    "3. completeness (1-5): Is the answer thorough?\n"
                    "4. hallucination: Does the answer contain info NOT in the context? (yes/no)\n\n"
                    "Return JSON with these fields plus a brief explanation for each."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Question: {question}\n\n"
                    f"Context: {context}\n\n"
                    f"Answer: {answer}"
                ),
            },
        ],
        temperature=0,
        response_format={"type": "json_object"},
        max_tokens=300,
    )

    import json
    return json.loads(response.choices[0].message.content)
```

#### Optimization Strategies

```python
# rag_optimizer.py
# Key strategies for improving RAG performance


# Strategy 1: Query Expansion
def expand_query(original_query: str) -> list[str]:
    """Generate multiple query variants for better retrieval."""
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {
                "role": "system",
                "content": "Generate 3 alternative phrasings of the query. Return one per line.",
            },
            {"role": "user", "content": original_query},
        ],
        temperature=0.7,
        max_tokens=100,
    )
    variants = response.choices[0].message.content.strip().split("\n")
    return [original_query] + [v.strip().lstrip("0123456789.-) ") for v in variants if v.strip()]


# Strategy 2: Hypothetical Document Embedding (HyDE)
def hyde_query(question: str) -> str:
    """Generate a hypothetical answer to use as the search query.
    This often retrieves better results than the question itself."""
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {
                "role": "system",
                "content": "Write a brief, informative passage that would answer this question. "
                           "The passage should sound like it comes from a textbook.",
            },
            {"role": "user", "content": question},
        ],
        temperature=0,
        max_tokens=150,
    )
    return response.choices[0].message.content


# Strategy 3: Re-ranking retrieved results
def rerank_results(question: str, chunks: list[str], top_n: int = 3) -> list[str]:
    """Use an LLM to re-rank retrieved chunks by relevance."""
    import json
    
    chunks_text = "\n".join([f"[{i}] {c}" for i, c in enumerate(chunks)])
    
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {
                "role": "system",
                "content": f"Given a question and {len(chunks)} text chunks, return JSON with "
                           f"'rankings': a list of chunk indices ordered by relevance (most relevant first).",
            },
            {
                "role": "user",
                "content": f"Question: {question}\n\nChunks:\n{chunks_text}",
            },
        ],
        temperature=0,
        response_format={"type": "json_object"},
        max_tokens=100,
    )
    
    result = json.loads(response.choices[0].message.content)
    rankings = result.get("rankings", list(range(len(chunks))))
    return [chunks[i] for i in rankings[:top_n]]
```

---

## Practice Problems — Part 6

### Problem 1 (Easy): Document Chunker

**Task:** Write a function that chunks a text file using recursive splitting (max 300 chars). Test with a sample document and print each chunk with its size.

<details>
<summary><strong>Solution</strong></summary>

```python
def recursive_chunk(text: str, max_size: int = 300) -> list[str]:
    separators = ["\n\n", "\n", ". ", " "]
    
    if len(text) <= max_size:
        return [text.strip()] if text.strip() else []
    
    for sep in separators:
        parts = text.split(sep)
        if len(parts) > 1:
            chunks = []
            current = ""
            for part in parts:
                test = current + (sep if current else "") + part
                if len(test) <= max_size:
                    current = test
                else:
                    if current.strip():
                        chunks.append(current.strip())
                    current = part
            if current.strip():
                chunks.append(current.strip())
            if len(chunks) > 1:
                return chunks
    
    # Fallback
    return [text[i:i+max_size].strip() for i in range(0, len(text), max_size)]


sample = """
Artificial intelligence (AI) is intelligence demonstrated by machines, as opposed to natural intelligence displayed by animals including humans. AI research has been defined as the field of study of intelligent agents.

Leading AI textbooks define the field as the study of "intelligent agents": any system that perceives its environment and takes actions that maximize its chance of achieving its goals.

Machine learning is a subset of AI. It is the study of computer algorithms that can improve automatically through experience and by the use of data.

Deep learning is a subset of machine learning. It uses neural networks with many layers (hence "deep") to analyze various factors of data.
"""

chunks = recursive_chunk(sample, max_size=300)
for i, chunk in enumerate(chunks):
    print(f"Chunk {i+1} ({len(chunk)} chars):")
    print(f"  {chunk[:80]}...")
    print()
```

</details>

---

### Problem 2 (Easy): Web Page Ingestion

**Task:** Write a function that takes a URL, extracts the text, chunks it, and stores it in ChromaDB. Test with any public documentation page.

<details>
<summary><strong>Solution</strong></summary>

```python
import requests
from bs4 import BeautifulSoup
import chromadb


def ingest_webpage(url: str, collection_name: str = "web_docs"):
    # Load
    response = requests.get(url, timeout=10)
    soup = BeautifulSoup(response.text, "html.parser")
    for tag in soup(["script", "style", "nav", "footer"]):
        tag.decompose()
    text = soup.get_text(separator="\n", strip=True)

    # Chunk (simple paragraph-based)
    paragraphs = [p.strip() for p in text.split("\n\n") if len(p.strip()) > 50]

    # Merge small paragraphs
    chunks = []
    current = ""
    for p in paragraphs:
        if len(current) + len(p) < 500:
            current += "\n\n" + p if current else p
        else:
            if current:
                chunks.append(current)
            current = p
    if current:
        chunks.append(current)

    # Store
    client = chromadb.Client()
    collection = client.get_or_create_collection(collection_name)
    
    collection.add(
        ids=[f"{collection_name}-{i}" for i in range(len(chunks))],
        documents=chunks,
        metadatas=[{"source": url, "chunk": i} for i in range(len(chunks))],
    )

    print(f"✅ Ingested {url}: {len(chunks)} chunks")
    return collection


# Test
# col = ingest_webpage("https://docs.python.org/3/tutorial/introduction.html")
# results = col.query(query_texts=["string operations"], n_results=2)
# print(results["documents"])
```

</details>

---

### Problem 3 (Medium): RAG with Source Citations

**Task:** Build a RAG system that answers questions AND provides exact quotes from the source documents as citations.

<details>
<summary><strong>Solution</strong></summary>

```python
import os
import json
from dotenv import load_dotenv
import chromadb
from chromadb.utils.embedding_functions import OpenAIEmbeddingFunction
from openai import OpenAI

load_dotenv()
oai = OpenAI()

embedding_fn = OpenAIEmbeddingFunction(
    api_key=os.getenv("OPENAI_API_KEY"),
    model_name="text-embedding-3-small",
)

client = chromadb.Client()
collection = client.create_collection("citations_demo", embedding_function=embedding_fn)

# Add documents
docs = [
    {"text": "FastAPI is built on top of Starlette and Pydantic. It was created by Sebastián Ramírez in 2018.", "source": "fastapi-history.txt"},
    {"text": "Pydantic uses Python type annotations for data validation. It is one of the most downloaded Python packages.", "source": "pydantic-overview.txt"},
    {"text": "Starlette is an ASGI framework that provides WebSocket support, GraphQL support, and background tasks.", "source": "starlette-docs.txt"},
]

collection.add(
    ids=[f"doc-{i}" for i in range(len(docs))],
    documents=[d["text"] for d in docs],
    metadatas=[{"source": d["source"]} for d in docs],
)


def ask_with_citations(question: str) -> dict:
    results = collection.query(query_texts=[question], n_results=3)
    
    context_parts = []
    for i in range(len(results["documents"][0])):
        src = results["metadatas"][0][i]["source"]
        txt = results["documents"][0][i]
        context_parts.append(f'[{src}]: "{txt}"')
    
    context = "\n\n".join(context_parts)
    
    response = oai.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {
                "role": "system",
                "content": (
                    "Answer the question using the context. "
                    "Include direct quotes from sources using this format: "
                    '"quote" (source: filename). '
                    "Return JSON with 'answer' and 'citations' (list of {quote, source})."
                ),
            },
            {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"},
        ],
        temperature=0,
        response_format={"type": "json_object"},
    )
    
    return json.loads(response.choices[0].message.content)


result = ask_with_citations("Who created FastAPI and what is it built on?")
print(f"Answer: {result['answer']}")
for c in result.get("citations", []):
    print(f"  📎 \"{c['quote']}\" — {c['source']}")
```

</details>

---

### Problem 4 (Medium): Query Expansion RAG

**Task:** Implement query expansion — generate 3 variants of the user's query, search with all of them, deduplicate results, then generate an answer.

<details>
<summary><strong>Solution</strong></summary>

```python
import os
from dotenv import load_dotenv
import chromadb
from chromadb.utils.embedding_functions import OpenAIEmbeddingFunction
from openai import OpenAI

load_dotenv()
oai = OpenAI()

embedding_fn = OpenAIEmbeddingFunction(
    api_key=os.getenv("OPENAI_API_KEY"), model_name="text-embedding-3-small"
)

client = chromadb.Client()
col = client.create_collection("expansion_demo", embedding_function=embedding_fn)

# Seed some knowledge
col.add(
    ids=[str(i) for i in range(5)],
    documents=[
        "Async programming in Python uses the asyncio module and async/await syntax for non-blocking I/O.",
        "FastAPI natively supports async endpoints. Define them with async def instead of def.",
        "Database connections should use async drivers like asyncpg for PostgreSQL.",
        "Background tasks in FastAPI run after the response is sent to the client.",
        "Concurrent requests are handled efficiently with Python's event loop.",
    ],
)


def expand_and_search(question: str, n_per_query: int = 3) -> str:
    # Step 1: Generate query variants
    variants_resp = oai.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": "Generate 3 search queries that would help answer this question. One per line. No numbering."},
            {"role": "user", "content": question},
        ],
        temperature=0.7,
        max_tokens=100,
    )
    
    queries = [question]
    for line in variants_resp.choices[0].message.content.strip().split("\n"):
        if line.strip():
            queries.append(line.strip())
    
    print(f"🔍 Queries: {queries}")
    
    # Step 2: Search with all queries, deduplicate
    seen = set()
    all_chunks = []
    
    for q in queries:
        results = col.query(query_texts=[q], n_results=n_per_query)
        for doc in results["documents"][0]:
            if doc not in seen:
                seen.add(doc)
                all_chunks.append(doc)
    
    print(f"📄 Retrieved {len(all_chunks)} unique chunks")
    
    # Step 3: Generate answer
    context = "\n".join([f"- {c}" for c in all_chunks])
    response = oai.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": "Answer based on the context. Be thorough."},
            {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"},
        ],
        temperature=0.3,
    )
    
    return response.choices[0].message.content


answer = expand_and_search("How does async work with FastAPI and databases?")
print(f"\n💬 {answer}")
```

</details>

---

### Problem 5 (Real-World): Full RAG Application with File Upload

**Task:** Build a complete RAG application that: accepts file paths as input, processes multiple file types (.txt, .md), stores everything in persistent ChromaDB, provides a search function, and provides an AI Q&A function with source citations.

<details>
<summary><strong>Solution</strong></summary>

```python
import os
from pathlib import Path
from dotenv import load_dotenv
import chromadb
from chromadb.utils.embedding_functions import OpenAIEmbeddingFunction
from openai import OpenAI

load_dotenv()


class RAGApplication:
    """Full RAG application with file ingestion, search, and Q&A."""

    def __init__(self, name: str = "my_rag", db_path: str = "./rag_app_db"):
        self.openai = OpenAI()
        self.embedding_fn = OpenAIEmbeddingFunction(
            api_key=os.getenv("OPENAI_API_KEY"),
            model_name="text-embedding-3-small",
        )
        self.chroma = chromadb.PersistentClient(path=db_path)
        self.collection = self.chroma.get_or_create_collection(
            name=name, embedding_function=self.embedding_fn
        )
        self._doc_counter = self.collection.count()

    def add_file(self, file_path: str, chunk_size: int = 400):
        """Ingest a file (txt or md)."""
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")

        text = path.read_text(encoding="utf-8")
        chunks = self._chunk(text, chunk_size)

        ids = []
        documents = []
        metadatas = []

        for i, chunk in enumerate(chunks):
            self._doc_counter += 1
            ids.append(f"doc-{self._doc_counter}")
            documents.append(chunk)
            metadatas.append({
                "source": path.name,
                "file_path": str(path),
                "chunk_index": i,
                "total_chunks": len(chunks),
            })

        self.collection.add(ids=ids, documents=documents, metadatas=metadatas)
        print(f"📄 Ingested '{path.name}': {len(chunks)} chunks")

    def add_directory(self, dir_path: str, extensions: list[str] = None):
        """Ingest all matching files from a directory."""
        if extensions is None:
            extensions = [".txt", ".md"]
        
        dir_path = Path(dir_path)
        count = 0
        for f in sorted(dir_path.rglob("*")):
            if f.suffix.lower() in extensions and f.is_file():
                self.add_file(str(f))
                count += 1
        print(f"✅ Ingested {count} files from {dir_path}")

    def search(self, query: str, n: int = 5) -> list[dict]:
        """Semantic search across all documents."""
        results = self.collection.query(query_texts=[query], n_results=n)
        
        output = []
        for i in range(len(results["documents"][0])):
            output.append({
                "text": results["documents"][0][i],
                "source": results["metadatas"][0][i]["source"],
                "distance": results["distances"][0][i],
            })
        return output

    def ask(self, question: str) -> dict:
        """Answer a question with source citations."""
        results = self.search(question, n=5)
        
        if not results:
            return {"answer": "No documents found.", "sources": []}

        context = "\n\n".join([
            f"[{r['source']}]: {r['text']}" for r in results
        ])

        response = self.openai.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Answer based on the context. Cite sources in parentheses. "
                        "If unsure, say so. Be concise but thorough."
                    ),
                },
                {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"},
            ],
            temperature=0.3,
            max_tokens=500,
        )

        sources = list(set(r["source"] for r in results))
        return {
            "answer": response.choices[0].message.content,
            "sources": sources,
            "chunks_used": len(results),
        }

    def _chunk(self, text: str, max_size: int) -> list[str]:
        separators = ["\n\n", "\n", ". ", " "]
        if len(text) <= max_size:
            return [text.strip()] if text.strip() else []
        
        for sep in separators:
            parts = text.split(sep)
            if len(parts) <= 1:
                continue
            chunks, current = [], ""
            for part in parts:
                test = current + (sep if current else "") + part
                if len(test) <= max_size:
                    current = test
                else:
                    if current.strip():
                        chunks.append(current.strip())
                    current = part
            if current.strip():
                chunks.append(current.strip())
            if len(chunks) > 1:
                return chunks
        
        return [text[i:i+max_size].strip() for i in range(0, len(text), max_size)]

    @property
    def stats(self) -> str:
        return f"📊 {self.collection.count()} chunks in '{self.collection.name}'"


# Interactive mode
if __name__ == "__main__":
    app = RAGApplication()
    print(app.stats)
    print("\nCommands: /add <path>, /search <query>, /ask <question>, /quit")

    while True:
        cmd = input("\n> ").strip()
        if cmd.startswith("/quit"):
            break
        elif cmd.startswith("/add "):
            path = cmd[5:].strip()
            try:
                if os.path.isdir(path):
                    app.add_directory(path)
                else:
                    app.add_file(path)
            except Exception as e:
                print(f"❌ {e}")
        elif cmd.startswith("/search "):
            query = cmd[8:].strip()
            for r in app.search(query, n=3):
                print(f"  [{r['distance']:.3f}] [{r['source']}] {r['text'][:80]}...")
        elif cmd.startswith("/ask "):
            question = cmd[5:].strip()
            result = app.ask(question)
            print(f"💬 {result['answer']}")
            print(f"📚 Sources: {', '.join(result['sources'])}")
        else:
            print("Unknown command. Use /add, /search, /ask, or /quit")
```

**Explanation:**
- This is a complete, working RAG application you can use immediately.
- Files are chunked, embedded, and stored persistently.
- Search finds relevant chunks by meaning.
- Q&A retrieves context and generates grounded answers with citations.
- The interactive CLI lets you add files, search, and ask questions.

</details>

---

## Summary — Part 6

| Concept | Key Takeaway |
|---------|-------------|
| **RAG** | Retrieve relevant docs → augment prompt → generate answer |
| **RAG vs fine-tuning** | RAG is cheaper, faster, and keeps data current |
| **Document loading** | Handle .txt, .md, .pdf, web pages |
| **Chunking** | Recursive splitting is the recommended strategy |
| **Chunk size** | 300-500 chars is the sweet spot for most use cases |
| **RAG pipeline** | Ingest → embed → store → retrieve → generate |
| **Source citations** | Ground answers with references to source documents |
| **Query expansion** | Multiple query variants improve retrieval recall |
| **HyDE** | Use a hypothetical answer as the search query |
| **Evaluation** | Check faithfulness, relevance, completeness |

**Next:** In Part 7, you'll learn **LangChain** — the most popular framework for building LLM applications.
