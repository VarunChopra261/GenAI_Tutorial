# GenAI Python Libraries Tutorial

**A comprehensive, beginner-to-advanced tutorial for mastering Generative AI with Python.**

> Build real-world GenAI applications — from your first API call to a production-ready AI Document Q&A System.

---

## 📋 Prerequisites

- **Python 3.10+** installed
- Basic Python knowledge (functions, classes, dicts, lists)
- A code editor (VS Code recommended)
- **API Keys** (you'll set these up in Part 1):
  - [OpenAI API Key](https://platform.openai.com/api-keys) (required)
  - [Google AI API Key](https://aistudio.google.com/apikey) (optional, for Gemini)

## 📦 Core Dependencies

```bash
pip install openai python-dotenv google-generativeai chromadb langchain langchain-openai langchain-core langchain-community langchain-chroma transformers torch numpy pypdf beautifulsoup4 requests instructor tiktoken
```

---

## 📚 Table of Contents

### Foundation

| Part | Topic | What You'll Learn |
|------|-------|-------------------|
| **[Part 1](Part_01_Introduction_and_Environment_Setup.md)** | **Introduction & Environment Setup** | LLM fundamentals, API keys, first AI call, tokens, temperature, error handling |
| **[Part 2](Part_02_Prompt_Engineering.md)** | **Prompt Engineering** | Zero-shot, few-shot, chain-of-thought, system prompts, JSON mode, prompt chaining |
| **[Part 3](Part_03_OpenAI_API_Deep_Dive.md)** | **OpenAI API Deep Dive** | Streaming, function calling, vision, audio (Whisper/TTS), token counting |
| **[Part 4](Part_04_Google_Gemini_API.md)** | **Google Gemini API** | Gemini models, multimodal, JSON output, chat sessions, multi-provider client |

### Data & Retrieval

| Part | Topic | What You'll Learn |
|------|-------|-------------------|
| **[Part 5](Part_05_Embeddings_and_Vector_Databases.md)** | **Embeddings & Vector Databases** | Embeddings, cosine similarity, ChromaDB, metadata filtering, semantic search |
| **[Part 6](Part_06_RAG_Fundamentals.md)** | **RAG Fundamentals** | Document loading, chunking strategies, complete RAG pipeline, evaluation, optimization |

### Frameworks

| Part | Topic | What You'll Learn |
|------|-------|-------------------|
| **[Part 7](Part_07_LangChain_Core.md)** | **LangChain Core** | LCEL, prompt templates, output parsers, streaming, batch processing |
| **[Part 8](Part_08_LangChain_RAG.md)** | **LangChain RAG** | Document loaders, text splitters, Chroma integration, conversational RAG |
| **[Part 9](Part_09_AI_Agents_and_Tools.md)** | **AI Agents & Tools** | ReAct pattern, agent from scratch, LangChain agents, custom tools, agent memory |

### Advanced

| Part | Topic | What You'll Learn |
|------|-------|-------------------|
| **[Part 10](Part_10_Hugging_Face_Transformers.md)** | **Hugging Face Transformers** | Local models, pipelines, tokenizers, NER, QA, zero-shot classification |
| **[Part 11](Part_11_Advanced_Patterns.md)** | **Advanced Patterns** | Instructor (structured output), caching, guardrails, model routing, cost optimization |

### Applications

| Part | Topic | What You'll Learn |
|------|-------|-------------------|
| **[Part 12](Part_12_Building_GenAI_Applications.md)** | **Building GenAI Applications** | FastAPI + LLM integration, chat API, RAG API, streaming SSE, deployment |
| **[Part 13](Part_13_Capstone_Document_QA_System.md)** | **🏆 Capstone: Document Q&A System** | Full-stack AI app: upload docs, ask questions, conversational RAG, streaming |

---

## 🎯 Tutorial Format

Each part follows a consistent, hands-on structure:

1. **Concept Explanation** — Clear, beginner-friendly theory with diagrams
2. **Step-by-Step Code** — Complete, runnable examples
3. **Code Explanation** — Line-by-line breakdowns of key patterns
4. **Practice Problems** — 5 problems per part (easy → real-world), all with solutions

---

## 🚀 Getting Started

```bash
# 1. Clone or create the tutorial directory
mkdir GenAI_Tutorial && cd GenAI_Tutorial

# 2. Create a virtual environment
python -m venv venv
venv\Scripts\activate  # Windows
# source venv/bin/activate  # Mac/Linux

# 3. Install dependencies
pip install openai python-dotenv

# 4. Set up your API key
echo OPENAI_API_KEY=sk-your-key-here > .env

# 5. Start with Part 1!
```

---

## 🏗️ What You'll Build

By the end of this tutorial, you'll have built:

- ✅ Multi-provider LLM clients (OpenAI + Gemini)
- ✅ Semantic search engines with vector databases
- ✅ Complete RAG pipelines from scratch
- ✅ LangChain applications with chains and agents
- ✅ AI agents that reason and use tools
- ✅ Production-ready GenAI APIs with FastAPI
- ✅ A capstone AI Document Q&A System

---

*Happy learning! 🧠✨*
