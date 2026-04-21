# Part 8: LangChain RAG

---

## Lesson 8.1 — LangChain Document Loaders

### Learning Objectives

- Load documents from files, web, and other sources using LangChain.
- Understand the `Document` object.

```bash
pip install langchain-community langchain-chroma pypdf beautifulsoup4
```

#### Dependencies

| Package | Purpose |
|---------|---------|
| `langchain-community` | Community integrations (loaders, tools) |
| `langchain-chroma` | ChromaDB integration for LangChain |

### Step-by-Step Code

```python
# lc_loaders.py
from langchain_community.document_loaders import (
    TextLoader,
    PyPDFLoader,
    WebBaseLoader,
    DirectoryLoader,
)

# ── Text files ──
loader = TextLoader("example.txt", encoding="utf-8")
docs = loader.load()
print(f"Loaded {len(docs)} document(s)")
print(f"Content preview: {docs[0].page_content[:100]}...")
print(f"Metadata: {docs[0].metadata}")


# ── PDF files ──
loader = PyPDFLoader("document.pdf")
pages = loader.load()  # Each page becomes a separate Document
print(f"\nPDF has {len(pages)} pages")
for page in pages[:2]:
    print(f"  Page {page.metadata['page']}: {page.page_content[:80]}...")


# ── Web pages ──
loader = WebBaseLoader("https://docs.python.org/3/tutorial/introduction.html")
docs = loader.load()
print(f"\nWeb page: {len(docs[0].page_content)} characters")


# ── Entire directory ──
loader = DirectoryLoader(
    "./documents/",
    glob="**/*.txt",  # Only txt files
    show_progress=True,
)
docs = loader.load()
print(f"\nLoaded {len(docs)} documents from directory")
```

#### The Document Object

```python
from langchain_core.documents import Document

# Every loaded document has:
doc = Document(
    page_content="The actual text content...",  # The text
    metadata={                                    # Structured metadata
        "source": "file.txt",
        "page": 0,
        "author": "John",
    },
)
```

---

## Lesson 8.2 — Text Splitters

### Learning Objectives

- Split documents into optimal chunks for RAG.
- Use `RecursiveCharacterTextSplitter` (the recommended default).
- Choose chunk size and overlap.

### Step-by-Step Code

```python
# lc_splitters.py
from langchain.text_splitter import (
    RecursiveCharacterTextSplitter,
    CharacterTextSplitter,
)

sample_text = """
# Python Basics

Python is a high-level, interpreted programming language. It was created by Guido van Rossum and first released in 1991. Python's design philosophy emphasizes code readability with the use of significant indentation.

## Variables and Types

Python is dynamically typed. You don't need to declare variable types — Python figures it out automatically. Common types include int, float, str, list, dict, and bool.

## Control Flow

Python uses if, elif, and else for conditional logic. For loops iterate over sequences like lists and strings. While loops repeat as long as a condition is true.

## Functions

Functions are defined with the def keyword. They can accept parameters and return values. Python supports default arguments, keyword arguments, and *args/**kwargs for flexible function signatures.

## Lists and Dictionaries

Lists are ordered, mutable sequences. Dictionaries are key-value pairs for fast lookups. Both support comprehension syntax for concise creation.
"""


# ── RecursiveCharacterTextSplitter (RECOMMENDED) ──

splitter = RecursiveCharacterTextSplitter(
    chunk_size=300,          # Max characters per chunk
    chunk_overlap=50,        # Overlap between chunks
    separators=["\n\n", "\n", ". ", " ", ""],  # Try these in order
    length_function=len,
)

chunks = splitter.create_documents([sample_text])

print("=== Recursive Splitter ===")
for i, chunk in enumerate(chunks):
    print(f"Chunk {i+1} ({len(chunk.page_content)} chars):")
    print(f"  '{chunk.page_content[:80]}...'")
    print()


# ── Split with metadata preservation ──

from langchain_core.documents import Document

docs = [
    Document(page_content=sample_text, metadata={"source": "python_tutorial.md"}),
]

chunks_with_meta = splitter.split_documents(docs)
print(f"Chunks with metadata: {len(chunks_with_meta)}")
print(f"  First chunk metadata: {chunks_with_meta[0].metadata}")
```

#### Chunk Size Guidelines

| Use Case | Chunk Size | Overlap |
|----------|-----------|---------|
| Q&A / ChatBot | 300-500 | 50-100 |
| Summarization | 500-1000 | 100-200 |
| Code analysis | 1000-2000 | 200-400 |
| Legal/Medical | 200-400 | 50-100 |

---

## Lesson 8.3 — LangChain + ChromaDB RAG Chain

### Learning Objectives

- Build a complete RAG chain with LangChain.
- Use `Chroma` vector store with LangChain.
- Create retrieval chains using LCEL.

### Step-by-Step Code

```python
# lc_rag.py
import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_chroma import Chroma
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_core.documents import Document

load_dotenv()


# ── Step 1: Create documents ──

documents = [
    Document(
        page_content=(
            "FastAPI is a modern, fast web framework for building APIs with Python 3.7+. "
            "It is based on standard Python type hints. FastAPI was created by Sebastián Ramírez. "
            "It is one of the fastest Python frameworks, on par with Node.js and Go. "
            "FastAPI is built on Starlette for web handling and Pydantic for data validation."
        ),
        metadata={"source": "fastapi_docs"},
    ),
    Document(
        page_content=(
            "SQLAlchemy is the most popular ORM for Python. It maps Python classes to database tables. "
            "The ORM provides a high-level API for CRUD operations. "
            "SQLAlchemy supports PostgreSQL, MySQL, SQLite, and other databases. "
            "Alembic is the migration tool for SQLAlchemy, handling schema changes."
        ),
        metadata={"source": "sqlalchemy_docs"},
    ),
    Document(
        page_content=(
            "Docker is a platform for containerizing applications. "
            "A Dockerfile defines the build steps for a container image. "
            "docker-compose manages multi-container applications with a YAML file. "
            "Containers are lightweight because they share the host OS kernel."
        ),
        metadata={"source": "docker_docs"},
    ),
]


# ── Step 2: Split documents ──

splitter = RecursiveCharacterTextSplitter(chunk_size=200, chunk_overlap=30)
chunks = splitter.split_documents(documents)
print(f"Split into {len(chunks)} chunks")


# ── Step 3: Create vector store ──

embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
vectorstore = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    persist_directory="./lc_chroma_db",
    collection_name="tutorial_docs",
)

# Create a retriever
retriever = vectorstore.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 3},  # Return top 3 chunks
)


# ── Step 4: Build RAG chain with LCEL ──

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.3)

rag_prompt = ChatPromptTemplate.from_messages([
    ("system",
     "You are a helpful technical assistant. Answer questions based ONLY on the "
     "provided context. If the context doesn't contain enough information, say so. "
     "Cite sources when possible."),
    ("user", "Context:\n{context}\n\nQuestion: {question}"),
])


def format_docs(docs):
    """Format retrieved documents into a context string."""
    return "\n\n".join(
        f"[{doc.metadata.get('source', 'unknown')}]: {doc.page_content}"
        for doc in docs
    )


rag_chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | rag_prompt
    | llm
    | StrOutputParser()
)


# ── Step 5: Ask questions! ──

questions = [
    "What is FastAPI built on?",
    "How do I manage database migrations?",
    "What is Docker used for?",
]

for q in questions:
    print(f"\n❓ {q}")
    answer = rag_chain.invoke(q)
    print(f"💬 {answer}")
```

---

## Lesson 8.4 — Conversational RAG with Memory

### Learning Objectives

- Add conversation memory to RAG.
- Build a chatbot that remembers previous questions.

### Step-by-Step Code

```python
# conversational_rag.py
import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableLambda
from langchain_core.messages import HumanMessage, AIMessage

load_dotenv()


# Setup (reuse existing vector store from previous lesson)
embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
vectorstore = Chroma(
    persist_directory="./lc_chroma_db",
    collection_name="tutorial_docs",
    embedding_function=embeddings,
)
retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.3)


# ── Step 1: Contextualize the question ──
# Rewrite follow-up questions to be standalone using conversation history.

contextualize_prompt = ChatPromptTemplate.from_messages([
    ("system",
     "Given a chat history and the latest user question, reformulate the question "
     "to be a standalone question that doesn't reference the chat history. "
     "Do NOT answer the question — just reformulate it. "
     "If the question is already standalone, return it as-is."),
    MessagesPlaceholder("chat_history"),
    ("user", "{input}"),
])

contextualize_chain = contextualize_prompt | llm | StrOutputParser()


# ── Step 2: RAG chain with history ──

rag_prompt = ChatPromptTemplate.from_messages([
    ("system",
     "You are a helpful technical assistant. Answer using the context provided. "
     "If you can't find the answer in the context, say so."),
    MessagesPlaceholder("chat_history"),
    ("user", "Context:\n{context}\n\nQuestion: {input}"),
])


def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)


def get_context(input_dict):
    """Contextualize the question based on history, then retrieve."""
    if input_dict.get("chat_history"):
        # Reformulate question using history
        standalone_q = contextualize_chain.invoke(input_dict)
    else:
        standalone_q = input_dict["input"]

    docs = retriever.invoke(standalone_q)
    return format_docs(docs)


conversational_rag = (
    RunnablePassthrough.assign(context=RunnableLambda(get_context))
    | rag_prompt
    | llm
    | StrOutputParser()
)


# ── Step 3: Chat loop ──

def chat():
    """Interactive conversational RAG."""
    chat_history = []
    print("🤖 Conversational RAG ready! ('quit' to exit)\n")

    while True:
        user_input = input("You: ").strip()
        if user_input.lower() in ("quit", "exit"):
            break

        response = conversational_rag.invoke({
            "input": user_input,
            "chat_history": chat_history,
        })

        print(f"AI: {response}\n")

        # Update history
        chat_history.append(HumanMessage(content=user_input))
        chat_history.append(AIMessage(content=response))


if __name__ == "__main__":
    chat()
```

**Example conversation:**

```
You: What is FastAPI?
AI: FastAPI is a modern, fast web framework for building APIs with Python...

You: Who created it?              ← Follow-up (refers to "it" = FastAPI)
AI: FastAPI was created by Sebastián Ramírez...

You: What is it built on?         ← Another follow-up
AI: FastAPI is built on Starlette for web handling and Pydantic for data validation...
```

---

## Lesson 8.5 — Advanced RAG Patterns

### Step-by-Step Code

#### Multi-Query Retriever

```python
# multi_query_rag.py
from langchain.retrievers.multi_query import MultiQueryRetriever
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_chroma import Chroma

embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
vectorstore = Chroma(
    persist_directory="./lc_chroma_db",
    collection_name="tutorial_docs",
    embedding_function=embeddings,
)

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.5)

# MultiQueryRetriever generates multiple query variants automatically
multi_retriever = MultiQueryRetriever.from_llm(
    retriever=vectorstore.as_retriever(search_kwargs={"k": 3}),
    llm=llm,
)

# It generates ~3 query variants internally, searches with each, and deduplicates
docs = multi_retriever.invoke("How to deploy a Python web application?")
print(f"Retrieved {len(docs)} unique documents")
for doc in docs:
    print(f"  [{doc.metadata.get('source', '?')}] {doc.page_content[:80]}...")
```

#### Self-Query Retriever

```python
# self_query_rag.py
# Automatically creates metadata filters from natural language queries

from langchain.retrievers.self_query.base import SelfQueryRetriever
from langchain.chains.query_constructor.schema import AttributeInfo
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_chroma import Chroma

# Define what metadata fields exist
metadata_field_info = [
    AttributeInfo(
        name="source",
        description="The source document (e.g., 'fastapi_docs', 'docker_docs')",
        type="string",
    ),
]

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
vectorstore = Chroma(
    persist_directory="./lc_chroma_db",
    collection_name="tutorial_docs",
    embedding_function=embeddings,
)

# The retriever can filter by metadata automatically
# "Tell me about Docker" → filters to source="docker_docs" + similarity search
retriever = SelfQueryRetriever.from_llm(
    llm=llm,
    vectorstore=vectorstore,
    document_contents="Technical documentation about Python tools and frameworks",
    metadata_field_info=metadata_field_info,
)
```

---

## Practice Problems — Part 8

### Problem 1 (Easy): Document Loading Pipeline

**Task:** Create a function that loads all `.md` files from a directory, splits them into chunks, and prints stats (total docs, total chunks, average chunk size).

<details>
<summary><strong>Solution</strong></summary>

```python
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter


def load_and_chunk(dir_path: str, chunk_size: int = 400, overlap: int = 50) -> list:
    loader = DirectoryLoader(
        dir_path,
        glob="**/*.md",
        loader_cls=TextLoader,
        loader_kwargs={"encoding": "utf-8"},
    )
    docs = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, chunk_overlap=overlap
    )
    chunks = splitter.split_documents(docs)

    sizes = [len(c.page_content) for c in chunks]
    print(f"📄 Documents loaded: {len(docs)}")
    print(f"📦 Chunks created: {len(chunks)}")
    print(f"📏 Avg chunk size: {sum(sizes)/len(sizes):.0f} chars")
    print(f"📏 Min/Max size: {min(sizes)}/{max(sizes)} chars")

    return chunks


# Usage:
# chunks = load_and_chunk("./my_docs/")
```

</details>

---

### Problem 2 (Easy): Simple LangChain RAG

**Task:** Load a single text file, create a Chroma vector store, and build a RAG chain that answers questions about the file.

<details>
<summary><strong>Solution</strong></summary>

```python
import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_chroma import Chroma
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

load_dotenv()

# Create a sample document
doc = Document(
    page_content=(
        "The Python Global Interpreter Lock (GIL) is a mutex that protects access to Python objects. "
        "It prevents multiple threads from executing Python bytecodes simultaneously. "
        "This means Python threads cannot achieve true parallelism for CPU-bound tasks. "
        "For I/O-bound tasks, threading still works well because the GIL is released during I/O operations. "
        "To achieve true parallelism, use multiprocessing or async I/O. "
        "Python 3.13 introduced an experimental free-threaded mode that removes the GIL."
    ),
    metadata={"source": "python_gil.txt"},
)

# Split & embed
splitter = RecursiveCharacterTextSplitter(chunk_size=200, chunk_overlap=30)
chunks = splitter.split_documents([doc])

vectorstore = Chroma.from_documents(
    chunks,
    OpenAIEmbeddings(model="text-embedding-3-small"),
)

retriever = vectorstore.as_retriever(search_kwargs={"k": 2})

chain = (
    {"context": retriever | (lambda docs: "\n".join(d.page_content for d in docs)),
     "question": RunnablePassthrough()}
    | ChatPromptTemplate.from_messages([
        ("system", "Answer based on context only."),
        ("user", "Context: {context}\n\nQuestion: {question}"),
    ])
    | ChatOpenAI(model="gpt-4o-mini", temperature=0)
    | StrOutputParser()
)

print(chain.invoke("Does threading work for I/O tasks in Python?"))
print(chain.invoke("What is the GIL?"))
```

</details>

---

### Problem 3 (Medium): RAG with Source Tracking

**Task:** Build a RAG chain that returns both the answer AND the source documents used. Return a dict with `answer` and `sources` keys.

<details>
<summary><strong>Solution</strong></summary>

```python
import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableLambda
from langchain_core.documents import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter

load_dotenv()

# Setup
docs = [
    Document(page_content="FastAPI uses Pydantic for validation.", metadata={"source": "fastapi.md"}),
    Document(page_content="Django uses its own form-based validation.", metadata={"source": "django.md"}),
    Document(page_content="Flask relies on external libraries for validation.", metadata={"source": "flask.md"}),
]

splitter = RecursiveCharacterTextSplitter(chunk_size=200, chunk_overlap=20)
chunks = splitter.split_documents(docs)

vectorstore = Chroma.from_documents(chunks, OpenAIEmbeddings(model="text-embedding-3-small"))
retriever = vectorstore.as_retriever(search_kwargs={"k": 2})
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)


def retrieve_and_format(question: str) -> dict:
    docs = retriever.invoke(question)
    context = "\n".join(d.page_content for d in docs)
    sources = list(set(d.metadata["source"] for d in docs))
    return {"context": context, "sources": sources, "question": question}


def generate_answer(data: dict) -> dict:
    prompt = ChatPromptTemplate.from_messages([
        ("system", "Answer based on context. Be concise."),
        ("user", "Context: {context}\n\nQuestion: {question}"),
    ])
    chain = prompt | llm | StrOutputParser()
    answer = chain.invoke({"context": data["context"], "question": data["question"]})
    return {"answer": answer, "sources": data["sources"]}


rag_with_sources = RunnableLambda(retrieve_and_format) | RunnableLambda(generate_answer)

result = rag_with_sources.invoke("How does FastAPI handle validation?")
print(f"Answer: {result['answer']}")
print(f"Sources: {result['sources']}")
```

</details>

---

### Problem 4 (Medium): Conversational RAG Chat

**Task:** Build a conversational RAG system where follow-up questions like "tell me more" or "what about X?" work correctly by contextualizing against chat history.

<details>
<summary><strong>Solution</strong></summary>

```python
import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableLambda
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.documents import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter

load_dotenv()

# Build knowledge base
docs = [
    Document(page_content="FastAPI supports async endpoints with async def. It uses Starlette's ASGI server.", metadata={"source": "fastapi"}),
    Document(page_content="FastAPI has automatic OpenAPI documentation at /docs and /redoc.", metadata={"source": "fastapi"}),
    Document(page_content="Django is a batteries-included framework with admin, ORM, and auth built in.", metadata={"source": "django"}),
]

chunks = RecursiveCharacterTextSplitter(chunk_size=200, chunk_overlap=20).split_documents(docs)
vs = Chroma.from_documents(chunks, OpenAIEmbeddings(model="text-embedding-3-small"))
retriever = vs.as_retriever(search_kwargs={"k": 2})
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.3)

# Contextualize chain
ctx_prompt = ChatPromptTemplate.from_messages([
    ("system", "Rewrite the question to be standalone. Don't answer it."),
    MessagesPlaceholder("history"),
    ("user", "{input}"),
])
ctx_chain = ctx_prompt | llm | StrOutputParser()

# Answer chain
answer_prompt = ChatPromptTemplate.from_messages([
    ("system", "Answer using the context. Be concise."),
    MessagesPlaceholder("history"),
    ("user", "Context:\n{context}\n\nQuestion: {input}"),
])


class ConversationalRAG:
    def __init__(self):
        self.history = []

    def ask(self, question: str) -> str:
        # Contextualize if there's history
        if self.history:
            standalone = ctx_chain.invoke({"input": question, "history": self.history})
        else:
            standalone = question

        # Retrieve
        docs = retriever.invoke(standalone)
        context = "\n".join(d.page_content for d in docs)

        # Generate
        chain = answer_prompt | llm | StrOutputParser()
        answer = chain.invoke({"input": question, "context": context, "history": self.history})

        # Update history
        self.history.append(HumanMessage(content=question))
        self.history.append(AIMessage(content=answer))

        return answer


chat = ConversationalRAG()
print(chat.ask("What is FastAPI?"))
print(chat.ask("Does it support async?"))     # "it" → FastAPI
print(chat.ask("How about documentation?"))    # contextual follow-up
```

</details>

---

### Problem 5 (Real-World): Multi-Document RAG Knowledge Base

**Task:** Build a RAG system that ingests multiple file types from a directory, stores them in a persistent Chroma DB, and provides both search and Q&A endpoints.

<details>
<summary><strong>Solution</strong></summary>

```python
import os
from pathlib import Path
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_chroma import Chroma
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

load_dotenv()


class LangChainRAG:
    """Production-grade RAG system using LangChain."""

    def __init__(self, db_path: str = "./langchain_rag_db", collection: str = "knowledge"):
        self.embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
        self.llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.3)
        self.splitter = RecursiveCharacterTextSplitter(chunk_size=400, chunk_overlap=50)
        self.vectorstore = Chroma(
            persist_directory=db_path,
            collection_name=collection,
            embedding_function=self.embeddings,
        )

    def ingest_directory(self, dir_path: str, extensions: list[str] = None):
        """Ingest all matching files from a directory."""
        if extensions is None:
            extensions = [".txt", ".md"]

        all_chunks = []
        for file in Path(dir_path).rglob("*"):
            if file.suffix.lower() in extensions and file.is_file():
                try:
                    text = file.read_text(encoding="utf-8")
                    doc = Document(page_content=text, metadata={"source": file.name, "path": str(file)})
                    chunks = self.splitter.split_documents([doc])
                    all_chunks.extend(chunks)
                    print(f"  📄 {file.name}: {len(chunks)} chunks")
                except Exception as e:
                    print(f"  ⚠️ {file.name}: {e}")

        if all_chunks:
            self.vectorstore.add_documents(all_chunks)
            print(f"✅ Total: {len(all_chunks)} chunks ingested")

    def search(self, query: str, k: int = 5) -> list[dict]:
        """Semantic search."""
        results = self.vectorstore.similarity_search_with_score(query, k=k)
        return [
            {"content": doc.page_content, "source": doc.metadata.get("source"), "score": float(score)}
            for doc, score in results
        ]

    def ask(self, question: str, k: int = 5) -> dict:
        """RAG Q&A with sources."""
        retriever = self.vectorstore.as_retriever(search_kwargs={"k": k})

        def format_docs(docs):
            sources = set()
            parts = []
            for d in docs:
                src = d.metadata.get("source", "unknown")
                sources.add(src)
                parts.append(f"[{src}]: {d.page_content}")
            return "\n\n".join(parts), list(sources)

        docs = retriever.invoke(question)
        context, sources = format_docs(docs)

        chain = (
            ChatPromptTemplate.from_messages([
                ("system", "Answer based on context. Cite sources. If unsure, say so."),
                ("user", "Context:\n{context}\n\nQuestion: {question}"),
            ])
            | self.llm
            | StrOutputParser()
        )

        answer = chain.invoke({"context": context, "question": question})
        return {"answer": answer, "sources": sources}


# Usage:
# rag = LangChainRAG()
# rag.ingest_directory("./my_documents/", extensions=[".txt", ".md"])
# result = rag.ask("How does authentication work?")
# print(result["answer"])
# print(result["sources"])
```

</details>

---

## Summary — Part 8

| Concept | Key Takeaway |
|---------|-------------|
| **Document loaders** | `TextLoader`, `PyPDFLoader`, `WebBaseLoader`, `DirectoryLoader` |
| **Document object** | `page_content` + `metadata` |
| **RecursiveCharacterTextSplitter** | The recommended default chunking strategy |
| **Chroma + LangChain** | `Chroma.from_documents()` and `.as_retriever()` |
| **RAG chain (LCEL)** | `{context: retriever, question: passthrough} \| prompt \| llm` |
| **Conversational RAG** | Contextualize follow-up questions using chat history |
| **MultiQueryRetriever** | Auto-generates multiple query variants for better recall |
| **Source tracking** | Return sources alongside answers for transparency |

**Next:** In Part 9, you'll build **AI Agents** — systems that can reason, plan, and use tools autonomously.
