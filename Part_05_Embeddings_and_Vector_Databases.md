# Part 5: Embeddings and Vector Databases

---

## Lesson 5.1 — What Are Embeddings?

### Learning Objectives

- Understand what embeddings are and why they matter.
- Visualize how embeddings capture meaning.
- Generate embeddings using OpenAI and Gemini.

### Concept Explanation

An **embedding** is a list of numbers (a vector) that represents the *meaning* of a piece of text. Texts with similar meanings have similar embeddings.

```
"The cat sat on the mat"  →  [0.12, -0.34, 0.78, ..., 0.23]   (1536 numbers)
"A kitten rested on a rug" →  [0.11, -0.33, 0.77, ..., 0.22]   (very similar!)
"Stock prices rose today"  →  [0.85, 0.12, -0.45, ..., -0.67]  (very different!)
```

#### Why Embeddings Matter

| Use Case | How Embeddings Help |
|----------|-------------------|
| **Semantic search** | Find documents by meaning, not keywords |
| **RAG** | Retrieve relevant context for LLM prompts |
| **Recommendation** | Find similar items (products, articles, etc.) |
| **Clustering** | Group related documents automatically |
| **Classification** | Categorize text by comparing to labeled examples |
| **Duplicate detection** | Find duplicate or near-duplicate content |

#### How Similarity Works

```
                     ┌─────────────────────────┐
                     │   Embedding Space        │
                     │                          │
                     │   "cat" •   • "kitten"   │  ← Close together (similar)
                     │                          │
                     │              • "puppy"   │  ← Somewhat close
                     │                          │
                     │                          │
                     │   "stock"  •             │  ← Far away (different topic)
                     │                          │
                     └─────────────────────────┘
```

**Cosine similarity** measures the angle between two vectors:
- **1.0** = identical meaning
- **0.0** = unrelated
- **-1.0** = opposite meaning (rare in practice)

### Step-by-Step Code

```python
# embeddings_intro.py
import os
from dotenv import load_dotenv
from openai import OpenAI
import numpy as np

load_dotenv()
client = OpenAI()


def get_embedding(text: str, model: str = "text-embedding-3-small") -> list[float]:
    """Get the embedding vector for a text string."""
    response = client.embeddings.create(
        input=text,
        model=model,
    )
    return response.data[0].embedding


def cosine_similarity(a: list[float], b: list[float]) -> float:
    """Calculate cosine similarity between two vectors."""
    a = np.array(a)
    b = np.array(b)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


# Generate embeddings
texts = [
    "The cat sat on the mat",
    "A kitten rested on a rug",
    "Dogs are loyal pets",
    "Stock prices rose sharply today",
    "The financial markets surged",
]

embeddings = [(text, get_embedding(text)) for text in texts]

# Compare similarities
print("=== Semantic Similarity ===\n")
for i in range(len(embeddings)):
    for j in range(i + 1, len(embeddings)):
        sim = cosine_similarity(embeddings[i][1], embeddings[j][1])
        print(f"  {sim:.3f}  '{embeddings[i][0]}' ↔ '{embeddings[j][0]}'")
```

**Expected output:**

```
=== Semantic Similarity ===

  0.891  'The cat sat on the mat' ↔ 'A kitten rested on a rug'
  0.762  'The cat sat on the mat' ↔ 'Dogs are loyal pets'
  0.198  'The cat sat on the mat' ↔ 'Stock prices rose sharply today'
  0.235  'The cat sat on the mat' ↔ 'The financial markets surged'
  0.702  'Dogs are loyal pets' ↔ 'A kitten rested on a rug'
  0.867  'Stock prices rose sharply today' ↔ 'The financial markets surged'
```

#### Embedding Models

| Model | Dimensions | Price per 1M tokens | Best For |
|-------|-----------|--------------------|---------| 
| `text-embedding-3-small` (OpenAI) | 1536 | $0.02 | Most tasks (recommended) |
| `text-embedding-3-large` (OpenAI) | 3072 | $0.13 | Maximum accuracy |
| `models/text-embedding-004` (Gemini) | 768 | Free (with limits) | Budget-friendly |

#### Dependency: numpy

| | |
|---|---|
| **Purpose** | Numerical computing library for vector operations |
| **Installation** | `pip install numpy` |
| **Usage** | Array operations, cosine similarity, linear algebra |

```bash
pip install numpy
```

---

## Lesson 5.2 — Semantic Search from Scratch

### Learning Objectives

- Build a simple semantic search engine using embeddings.
- Understand the search pipeline: embed → compare → rank.

### Step-by-Step Code

```python
# semantic_search.py
import os
from dotenv import load_dotenv
from openai import OpenAI
import numpy as np

load_dotenv()
client = OpenAI()


class SimpleSemanticSearch:
    """
    A minimal semantic search engine.
    Embeds documents and finds the most relevant ones for a query.
    """

    def __init__(self, model: str = "text-embedding-3-small"):
        self.model = model
        self.documents: list[str] = []
        self.embeddings: list[list[float]] = []

    def add_documents(self, docs: list[str]):
        """Add documents and compute their embeddings."""
        self.documents.extend(docs)

        # Batch embed all documents at once (efficient!)
        response = client.embeddings.create(input=docs, model=self.model)

        for item in response.data:
            self.embeddings.append(item.embedding)

        print(f"✅ Added {len(docs)} documents (total: {len(self.documents)})")

    def search(self, query: str, top_k: int = 3) -> list[dict]:
        """Find the most relevant documents for a query."""
        # Embed the query
        query_response = client.embeddings.create(input=query, model=self.model)
        query_embedding = np.array(query_response.data[0].embedding)

        # Calculate similarity with all documents
        results = []
        for i, doc_embedding in enumerate(self.embeddings):
            sim = float(
                np.dot(query_embedding, doc_embedding)
                / (np.linalg.norm(query_embedding) * np.linalg.norm(doc_embedding))
            )
            results.append({"document": self.documents[i], "similarity": sim, "rank": 0})

        # Sort by similarity (highest first)
        results.sort(key=lambda x: x["similarity"], reverse=True)

        # Assign ranks
        for i, r in enumerate(results[:top_k]):
            r["rank"] = i + 1

        return results[:top_k]


# ── Usage ──

search = SimpleSemanticSearch()

# Add a knowledge base
search.add_documents([
    "Python is a high-level programming language known for its readability.",
    "FastAPI is a modern web framework for building APIs with Python.",
    "Machine learning uses algorithms to learn patterns from data.",
    "Docker containers package applications with their dependencies.",
    "PostgreSQL is a powerful open-source relational database.",
    "React is a JavaScript library for building user interfaces.",
    "Neural networks are inspired by the structure of the human brain.",
    "Git is a version control system for tracking code changes.",
    "REST APIs use HTTP methods like GET, POST, PUT, DELETE.",
    "Kubernetes orchestrates containerized applications at scale.",
])

# Search by meaning (not keywords!)
queries = [
    "How do I build a web API?",
    "What is deep learning?",
    "How to manage database?",
]

for query in queries:
    print(f"\n🔍 Query: '{query}'")
    results = search.search(query, top_k=3)
    for r in results:
        print(f"  #{r['rank']} [{r['similarity']:.3f}] {r['document']}")
```

---

## Lesson 5.3 — Introduction to ChromaDB

### Learning Objectives

- Set up ChromaDB as a vector database.
- Store and query embeddings efficiently.
- Use metadata filtering.

#### Dependency: chromadb

| | |
|---|---|
| **Purpose** | Open-source vector database for storing and querying embeddings |
| **Installation** | `pip install chromadb` |
| **Features** | In-memory or persistent storage, metadata filtering, auto-embedding |

```bash
pip install chromadb
```

### Concept Explanation

A **vector database** is a specialized database designed to store, index, and query embedding vectors efficiently. Instead of SQL queries, you search by similarity.

```
Traditional DB:   SELECT * FROM docs WHERE title LIKE '%python%'  (keyword match)
Vector DB:        query("How to build an API") → finds relevant docs by meaning
```

#### Why Use a Vector DB (vs. NumPy)?

| Feature | NumPy (DIY) | ChromaDB |
|---------|------------|----------|
| Storage | In-memory only | Persistent |
| Scalability | ~10K documents | Millions |
| Metadata | Not built-in | Built-in filtering |
| Speed | Linear scan | Optimized indexing |
| Ease of use | Manual | Automatic |

### Step-by-Step Code

```python
# chroma_basics.py
import chromadb


# ── Step 1: Create a client and collection ──

# In-memory (data lost when program exits)
client = chromadb.Client()

# For persistent storage, use:
# client = chromadb.PersistentClient(path="./chroma_db")

# A collection is like a table — it holds documents and their embeddings
collection = client.create_collection(
    name="knowledge_base",
    metadata={"description": "My first vector database"},
)


# ── Step 2: Add documents ──

collection.add(
    documents=[
        "Python is great for data science and machine learning.",
        "JavaScript dominates web development and frontend frameworks.",
        "FastAPI is the fastest Python web framework for APIs.",
        "Docker simplifies application deployment with containers.",
        "PostgreSQL is an advanced open-source relational database.",
        "React and Vue are popular frontend JavaScript frameworks.",
        "TensorFlow and PyTorch are leading deep learning frameworks.",
        "Redis is an in-memory data store used for caching.",
    ],
    ids=["doc1", "doc2", "doc3", "doc4", "doc5", "doc6", "doc7", "doc8"],
    metadatas=[
        {"category": "language", "difficulty": "beginner"},
        {"category": "language", "difficulty": "beginner"},
        {"category": "framework", "difficulty": "intermediate"},
        {"category": "devops", "difficulty": "intermediate"},
        {"category": "database", "difficulty": "intermediate"},
        {"category": "framework", "difficulty": "beginner"},
        {"category": "ml", "difficulty": "advanced"},
        {"category": "database", "difficulty": "intermediate"},
    ],
)

print(f"✅ Collection '{collection.name}' has {collection.count()} documents")


# ── Step 3: Query by meaning ──

results = collection.query(
    query_texts=["How to build a web application?"],
    n_results=3,
)

print("\n🔍 Query: 'How to build a web application?'")
for i in range(len(results["documents"][0])):
    print(f"  #{i+1} [{results['distances'][0][i]:.3f}] {results['documents'][0][i]}")


# ── Step 4: Query with metadata filter ──

results = collection.query(
    query_texts=["best tools for AI"],
    n_results=3,
    where={"category": "ml"},  # Only search ML-related docs
)

print("\n🔍 Query: 'best tools for AI' (filtered: category=ml)")
for i in range(len(results["documents"][0])):
    print(f"  #{i+1} {results['documents'][0][i]}")
```

> **Note:** ChromaDB uses its own embedding model by default (all-MiniLM-L6-v2). You can also use OpenAI embeddings with it (shown in next lesson).

---

## Lesson 5.4 — ChromaDB with OpenAI Embeddings

### Learning Objectives

- Use OpenAI embeddings with ChromaDB.
- Build a production-quality knowledge base.

### Step-by-Step Code

```python
# chroma_with_openai.py
import os
from dotenv import load_dotenv
import chromadb
from chromadb.utils.embedding_functions import OpenAIEmbeddingFunction

load_dotenv()


# Use OpenAI's embedding model with ChromaDB
embedding_fn = OpenAIEmbeddingFunction(
    api_key=os.getenv("OPENAI_API_KEY"),
    model_name="text-embedding-3-small",
)

# Persistent storage (survives program restart)
client = chromadb.PersistentClient(path="./chroma_db")

# Create collection with OpenAI embeddings
collection = client.get_or_create_collection(
    name="tech_knowledge",
    embedding_function=embedding_fn,
)


# ── Add a knowledge base ──

knowledge = [
    {
        "id": "py-basics",
        "text": "Python uses indentation for code blocks instead of braces. "
                "Variables are dynamically typed. Lists, dicts, and tuples are core data structures.",
        "meta": {"topic": "python", "level": "beginner"},
    },
    {
        "id": "py-async",
        "text": "Python's asyncio module enables asynchronous programming. "
                "Use async def and await for non-blocking I/O operations.",
        "meta": {"topic": "python", "level": "advanced"},
    },
    {
        "id": "fastapi-intro",
        "text": "FastAPI is a modern Python web framework that auto-generates API documentation. "
                "It uses Python type hints for validation and supports async natively.",
        "meta": {"topic": "fastapi", "level": "intermediate"},
    },
    {
        "id": "docker-basics",
        "text": "Docker packages applications into containers. A Dockerfile defines the build steps. "
                "docker-compose manages multi-container applications.",
        "meta": {"topic": "devops", "level": "intermediate"},
    },
    {
        "id": "sql-basics",
        "text": "SQL databases use tables with rows and columns. JOIN combines data from multiple tables. "
                "Indexes speed up queries. Transactions ensure data consistency.",
        "meta": {"topic": "database", "level": "beginner"},
    },
]

# Only add if collection is empty
if collection.count() == 0:
    collection.add(
        ids=[k["id"] for k in knowledge],
        documents=[k["text"] for k in knowledge],
        metadatas=[k["meta"] for k in knowledge],
    )
    print(f"✅ Added {len(knowledge)} documents")
else:
    print(f"📚 Collection already has {collection.count()} documents")


# ── Search ──

def search(query: str, n: int = 3, filter_meta: dict = None):
    """Search the knowledge base."""
    params = {"query_texts": [query], "n_results": n}
    if filter_meta:
        params["where"] = filter_meta

    results = collection.query(**params)

    print(f"\n🔍 '{query}'")
    for i in range(len(results["documents"][0])):
        doc = results["documents"][0][i]
        dist = results["distances"][0][i]
        meta = results["metadatas"][0][i]
        print(f"  [{dist:.3f}] [{meta['topic']}/{meta['level']}] {doc[:80]}...")


search("How does async work in Python?")
search("How to containerize an app?")
search("beginner programming concepts", filter_meta={"level": "beginner"})
```

---

## Lesson 5.5 — Advanced ChromaDB Operations

### Learning Objectives

- Update and delete documents.
- Use complex metadata filters.
- Understand ChromaDB best practices.

### Step-by-Step Code

```python
# chroma_advanced.py
import os
from dotenv import load_dotenv
import chromadb
from chromadb.utils.embedding_functions import OpenAIEmbeddingFunction

load_dotenv()

embedding_fn = OpenAIEmbeddingFunction(
    api_key=os.getenv("OPENAI_API_KEY"),
    model_name="text-embedding-3-small",
)

client = chromadb.PersistentClient(path="./chroma_db")
collection = client.get_or_create_collection("advanced_demo", embedding_function=embedding_fn)


# ── Upsert (Update or Insert) ──

collection.upsert(
    ids=["doc1", "doc2", "doc3"],
    documents=[
        "Python 3.12 introduced significant performance improvements.",
        "FastAPI 0.110 added native support for OpenAPI 3.1.",
        "Docker Desktop 4.27 improved Kubernetes support.",
    ],
    metadatas=[
        {"topic": "python", "year": 2024, "type": "update"},
        {"topic": "fastapi", "year": 2024, "type": "update"},
        {"topic": "docker", "year": 2024, "type": "update"},
    ],
)


# ── Complex Metadata Filters ──

# AND filter: topic is python AND year is 2024
results = collection.query(
    query_texts=["performance improvements"],
    n_results=5,
    where={"$and": [{"topic": "python"}, {"year": 2024}]},
)

# OR filter: topic is python OR topic is fastapi
results = collection.query(
    query_texts=["web development"],
    n_results=5,
    where={"$or": [{"topic": "python"}, {"topic": "fastapi"}]},
)

# Comparison operators
results = collection.query(
    query_texts=["recent updates"],
    n_results=5,
    where={"year": {"$gte": 2024}},  # year >= 2024
)


# ── Get documents by ID ──

docs = collection.get(ids=["doc1", "doc2"])
print(f"Retrieved: {docs['documents']}")


# ── Delete documents ──

collection.delete(ids=["doc3"])
print(f"After deletion: {collection.count()} documents remain")


# ── Delete by metadata ──

collection.delete(where={"type": "update"})
```

#### ChromaDB Filter Operators

| Operator | Meaning | Example |
|----------|---------|---------|
| `$eq` | Equal (default) | `{"topic": "python"}` |
| `$ne` | Not equal | `{"topic": {"$ne": "python"}}` |
| `$gt` | Greater than | `{"year": {"$gt": 2023}}` |
| `$gte` | Greater or equal | `{"year": {"$gte": 2024}}` |
| `$lt` | Less than | `{"year": {"$lt": 2025}}` |
| `$in` | In list | `{"topic": {"$in": ["python", "fastapi"]}}` |
| `$nin` | Not in list | `{"topic": {"$nin": ["docker"]}}` |
| `$and` | All conditions | `{"$and": [{...}, {...}]}` |
| `$or` | Any condition | `{"$or": [{...}, {...}]}` |

---

## Practice Problems — Part 5

### Problem 1 (Easy): Embedding Comparison

**Task:** Embed 6 sentences (3 about animals, 3 about technology) and print the cosine similarity matrix showing that within-topic pairs are more similar.

<details>
<summary><strong>Solution</strong></summary>

```python
import os
from dotenv import load_dotenv
from openai import OpenAI
import numpy as np

load_dotenv()
client = OpenAI()

sentences = [
    "Cats are independent and love to nap in sunny spots.",
    "Dogs are loyal companions who enjoy walks and playtime.",
    "Parrots can mimic human speech and live for decades.",
    "Python is a versatile programming language for data science.",
    "Machine learning algorithms learn patterns from training data.",
    "Cloud computing provides on-demand IT resources over the internet.",
]

# Batch embed
response = client.embeddings.create(input=sentences, model="text-embedding-3-small")
embeddings = [np.array(d.embedding) for d in response.data]

# Similarity matrix
print("Cosine Similarity Matrix:")
print(f"{'':30s}", end="")
for i in range(len(sentences)):
    print(f"  S{i+1}", end="")
print()

for i in range(len(embeddings)):
    label = sentences[i][:28] + ".."
    print(f"{label:30s}", end="")
    for j in range(len(embeddings)):
        sim = float(np.dot(embeddings[i], embeddings[j]) / 
                    (np.linalg.norm(embeddings[i]) * np.linalg.norm(embeddings[j])))
        print(f" {sim:.2f}", end="")
    print()
```

</details>

---

### Problem 2 (Easy): ChromaDB CRUD

**Task:** Create a ChromaDB collection, add 5 documents, query it, update one document, delete another, and verify the final state.

<details>
<summary><strong>Solution</strong></summary>

```python
import chromadb

client = chromadb.Client()

# Create
collection = client.create_collection("crud_demo")

# Add
collection.add(
    ids=["1", "2", "3", "4", "5"],
    documents=[
        "Python is easy to learn.",
        "JavaScript runs in browsers.",
        "Rust is fast and memory-safe.",
        "Go is great for concurrency.",
        "Java is enterprise-grade.",
    ],
    metadatas=[
        {"type": "scripting"},
        {"type": "scripting"},
        {"type": "systems"},
        {"type": "systems"},
        {"type": "enterprise"},
    ],
)
print(f"After add: {collection.count()} docs")

# Query
results = collection.query(query_texts=["fast programming language"], n_results=2)
print(f"Query results: {results['documents'][0]}")

# Update
collection.update(ids=["1"], documents=["Python 3.12 has great performance."])
updated = collection.get(ids=["1"])
print(f"After update: {updated['documents']}")

# Delete
collection.delete(ids=["5"])
print(f"After delete: {collection.count()} docs")

# Verify
all_docs = collection.get()
print(f"Final IDs: {all_docs['ids']}")
```

</details>

---

### Problem 3 (Medium): Semantic FAQ Search

**Task:** Build a FAQ search system where the user asks a question in natural language and gets the best matching FAQ + answer.

<details>
<summary><strong>Solution</strong></summary>

```python
import os
from dotenv import load_dotenv
import chromadb
from chromadb.utils.embedding_functions import OpenAIEmbeddingFunction

load_dotenv()

embedding_fn = OpenAIEmbeddingFunction(
    api_key=os.getenv("OPENAI_API_KEY"),
    model_name="text-embedding-3-small",
)

client = chromadb.Client()
collection = client.create_collection("faq", embedding_function=embedding_fn)

# FAQ data
faqs = [
    {"q": "How do I reset my password?", "a": "Go to Settings > Security > Reset Password."},
    {"q": "What payment methods do you accept?", "a": "We accept Visa, Mastercard, PayPal, and Apple Pay."},
    {"q": "How do I cancel my subscription?", "a": "Go to Settings > Billing > Cancel Subscription."},
    {"q": "What is your refund policy?", "a": "Full refund within 30 days. No questions asked."},
    {"q": "How do I contact support?", "a": "Email support@example.com or use the in-app chat."},
    {"q": "Is there a mobile app?", "a": "Yes! Available on iOS and Android. Search 'OurApp' in the store."},
    {"q": "How do I export my data?", "a": "Go to Settings > Data > Export. You'll receive a CSV file."},
]

collection.add(
    ids=[f"faq-{i}" for i in range(len(faqs))],
    documents=[f["q"] for f in faqs],
    metadatas=[{"answer": f["a"]} for f in faqs],
)


def search_faq(question: str, threshold: float = 0.5) -> str:
    results = collection.query(query_texts=[question], n_results=1)

    if results["distances"][0][0] > threshold:
        return "Sorry, I couldn't find a matching FAQ. Please contact support."

    best_q = results["documents"][0][0]
    best_a = results["metadatas"][0][0]["answer"]
    score = 1 - results["distances"][0][0]  # Convert distance to similarity

    return f"Q: {best_q}\nA: {best_a}\n(Confidence: {score:.0%})"


# Test
queries = [
    "I forgot my password",
    "Do you have an iPhone app?",
    "Can I get my money back?",
    "What's the weather today?",  # Unrelated
]

for q in queries:
    print(f"\n❓ {q}")
    print(search_faq(q))
```

</details>

---

### Problem 4 (Medium): Document Similarity Clustering

**Task:** Embed 12 short texts about 3 topics (cooking, sports, technology), then cluster them by finding which documents are most similar to each other.

<details>
<summary><strong>Solution</strong></summary>

```python
import os
from dotenv import load_dotenv
from openai import OpenAI
import numpy as np

load_dotenv()
client = OpenAI()

texts = [
    # Cooking
    "How to make the perfect pasta carbonara",
    "Essential knife skills every home cook needs",
    "The science behind bread baking and gluten",
    "Best spice combinations for Indian cuisine",
    # Sports
    "Basketball dribbling techniques for beginners",
    "Marathon training schedule for first-timers",
    "How to improve your tennis serve",
    "Swimming butterfly stroke technique breakdown",
    # Technology
    "Introduction to machine learning algorithms",
    "How blockchain technology works explained simply",
    "Best practices for cloud infrastructure management",
    "Understanding cybersecurity threat detection",
]

response = client.embeddings.create(input=texts, model="text-embedding-3-small")
embeddings = np.array([d.embedding for d in response.data])

# Simple clustering: for each doc, find its 2 nearest neighbors
print("=== Nearest Neighbors Clustering ===\n")
for i, text in enumerate(texts):
    similarities = []
    for j in range(len(embeddings)):
        if i != j:
            sim = float(np.dot(embeddings[i], embeddings[j]) /
                        (np.linalg.norm(embeddings[i]) * np.linalg.norm(embeddings[j])))
            similarities.append((j, sim))
    
    similarities.sort(key=lambda x: x[1], reverse=True)
    top_2 = similarities[:2]
    
    print(f"📄 '{text}'")
    for idx, sim in top_2:
        print(f"   ↳ [{sim:.3f}] '{texts[idx]}'")
    print()
```

</details>

---

### Problem 5 (Real-World): Persistent Knowledge Base with Search and Chat

**Task:** Build a complete knowledge base system that: stores documents in persistent ChromaDB, provides semantic search, and uses retrieved documents to answer questions via OpenAI.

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

openai_client = OpenAI()

embedding_fn = OpenAIEmbeddingFunction(
    api_key=os.getenv("OPENAI_API_KEY"),
    model_name="text-embedding-3-small",
)


class KnowledgeBase:
    """
    A persistent knowledge base with semantic search and AI-powered Q&A.
    This is a simplified RAG system!
    """

    def __init__(self, collection_name: str = "knowledge", db_path: str = "./kb_data"):
        self.chroma = chromadb.PersistentClient(path=db_path)
        self.collection = self.chroma.get_or_create_collection(
            name=collection_name,
            embedding_function=embedding_fn,
        )

    def add(self, text: str, source: str = "manual", doc_id: str = None):
        """Add a document to the knowledge base."""
        if doc_id is None:
            doc_id = f"doc-{self.collection.count() + 1}"

        self.collection.add(
            ids=[doc_id],
            documents=[text],
            metadatas=[{"source": source}],
        )
        print(f"✅ Added: '{text[:50]}...' (id: {doc_id})")

    def search(self, query: str, n: int = 3) -> list[dict]:
        """Search for relevant documents."""
        results = self.collection.query(query_texts=[query], n_results=n)

        output = []
        for i in range(len(results["documents"][0])):
            output.append({
                "text": results["documents"][0][i],
                "distance": results["distances"][0][i],
                "metadata": results["metadatas"][0][i],
            })
        return output

    def ask(self, question: str, n_context: int = 3) -> str:
        """Answer a question using retrieved context (simple RAG)."""
        # Step 1: Retrieve relevant context
        relevant = self.search(question, n=n_context)
        context = "\n".join([f"- {r['text']}" for r in relevant])

        # Step 2: Ask the LLM with context
        response = openai_client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Answer the user's question based ONLY on the provided context. "
                        "If the context doesn't contain the answer, say 'I don't have enough information.' "
                        "Cite which piece of context you used."
                    ),
                },
                {
                    "role": "user",
                    "content": f"Context:\n{context}\n\nQuestion: {question}",
                },
            ],
            temperature=0.3,
            max_tokens=300,
        )

        return response.choices[0].message.content

    @property
    def count(self) -> int:
        return self.collection.count()


# ── Usage ──

kb = KnowledgeBase()

# Add knowledge
if kb.count == 0:
    kb.add("FastAPI uses Python type hints for automatic validation and documentation.")
    kb.add("SQLAlchemy is the most popular ORM for Python database operations.")
    kb.add("Docker containers are lightweight and share the host OS kernel.")
    kb.add("JWT tokens contain encoded claims and are used for stateless authentication.")
    kb.add("Alembic handles database migrations for SQLAlchemy models.")

print(f"\n📚 Knowledge base has {kb.count} documents")

# Search
print("\n=== Search Results ===")
results = kb.search("How to authenticate users?")
for r in results:
    print(f"  [{r['distance']:.3f}] {r['text'][:60]}...")

# AI-powered Q&A
print("\n=== Q&A ===")
answer = kb.ask("How does FastAPI handle data validation?")
print(f"Q: How does FastAPI handle data validation?")
print(f"A: {answer}")
```

**Explanation:**
- This is a **simplified RAG system** — the pattern you'll learn in depth in Part 6.
- Documents are persisted in ChromaDB (survives restart).
- `search()` finds relevant documents using semantic similarity.
- `ask()` retrieves context and feeds it to GPT for a grounded answer.
- The system prompt constrains the model to only use provided context.

</details>

---

## Summary — Part 5

| Concept | Key Takeaway |
|---------|-------------|
| **Embedding** | A vector of numbers representing text meaning |
| **Cosine similarity** | 1.0 = identical, 0.0 = unrelated |
| **text-embedding-3-small** | Best cost/quality for most use cases |
| **ChromaDB** | Open-source vector database for storing/querying embeddings |
| **Collection** | ChromaDB's equivalent of a table |
| **Metadata filtering** | Filter results by structured fields ($and, $or, $gt, etc.) |
| **Persistent storage** | `PersistentClient(path=...)` saves data to disk |
| **Semantic search** | Find documents by meaning, not keywords |
| **Simple RAG** | Retrieve context + feed to LLM = grounded answers |

**Next:** In Part 6, you'll build a **full RAG pipeline** — loading documents, chunking, and building a production-grade retrieval system.
