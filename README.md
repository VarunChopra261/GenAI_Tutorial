<div align="center">
  <h1>✨ GenAI Masterclass: Zero to Production ✨</h1>
  
  <p><strong>A comprehensive, project-based tutorial for mastering Generative AI with Python.</strong></p>

  <p>
    <img alt="Python Version" src="https://img.shields.io/badge/Python-3.10+-blue?style=for-the-badge&logo=python&logoColor=white" />
    <img alt="OpenAI" src="https://img.shields.io/badge/OpenAI-API-412991?style=for-the-badge&logo=openai&logoColor=white" />
    <img alt="LangChain" src="https://img.shields.io/badge/LangChain-Integration-green?style=for-the-badge&logo=chainlink&logoColor=white" />
    <img alt="Hugging Face" src="https://img.shields.io/badge/Hugging_Face-Transformers-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black" />
  </p>

  <br />
</div>

> Build real-world GenAI applications — from your very first API call all the way to a feature-rich Production-Ready AI Document Q&A System.

---

## 🌟 Why this Tutorial?

Welcome to the **GenAI Python Libraries Tutorial**! This guide takes you on a structured journey through modern Generative AI development. 

Whether you're exploring prompted completions, integrating LangChain, building robust Retrieval-Augmented Generation (RAG) pipelines, or deploying a multi-document interactive full-stack app — every concept comes with **clear explanations**, **runnable code examples**, and **practice exercises (with solutions!)**.

---

## 📋 Prerequisites

To get the most out of this tutorial, ensure you have:

- 🐍 **Python 3.10+** installed
- 🧠 **Basic Python Knowledge** (functions, classes, dictionaries, lists)
- 💻 **Code Editor** (VS Code recommended)
- 🔑 **API Keys**:
  - [OpenAI API Key](https://platform.openai.com/api-keys) *(Required)*
  - [Google AI API Key](https://aistudio.google.com/apikey) *(Optional, for Part 4)*

---

## 📦 Core Dependencies

Kickstart your environment by installing the necessary, cutting-edge libraries:

```bash
pip install openai python-dotenv google-generativeai chromadb langchain langchain-openai langchain-core langchain-community langchain-chroma transformers torch numpy pypdf beautifulsoup4 requests instructor tiktoken
```

---

## 📚 Curriculum / Table of Contents

Explore 13 deeply comprehensive modules broken down into digestible learning tracks:

### 🔰 Level 1 : Foundation

| Focus Area | Topic & Code Link | What You'll Learn |
| :---: | :--- | :--- |
| **Part 1** | 🚀 **[Introduction & Environment Setup](Part_01_Introduction_and_Environment_Setup.md)** | LLM fundamentals, API keys, first AI call, tokens, temperature, error handling |
| **Part 2** | 🗣️ **[Prompt Engineering](Part_02_Prompt_Engineering.md)** | Zero-shot, few-shot, chain-of-thought, system prompts, JSON mode, prompt chaining |
| **Part 3** | 🔍 **[OpenAI API Deep Dive](Part_03_OpenAI_API_Deep_Dive.md)** | Streaming, function calling, vision, audio (Whisper/TTS), token counting |
| **Part 4** | 🌌 **[Google Gemini API](Part_04_Google_Gemini_API.md)** | Gemini models, multimodal workflows, JSON output, multi-provider client usage |

### 🧭 Level 2 : Data & Retrieval

| Focus Area | Topic & Code Link | What You'll Learn |
| :---: | :--- | :--- |
| **Part 5** | 🔢 **[Embeddings & Vector Databases](Part_05_Embeddings_and_Vector_Databases.md)** | Embeddings, cosine similarity, ChromaDB, metadata filtering, semantic search |
| **Part 6** | ⚡ **[RAG Fundamentals](Part_06_RAG_Fundamentals.md)** | Document loading, chunking strategies, a complete RAG pipeline, evaluation |

### 🏗️ Level 3 : Ecosystem Frameworks

| Focus Area | Topic & Code Link | What You'll Learn |
| :---: | :--- | :--- |
| **Part 7** | 🔗 **[LangChain Core](Part_07_LangChain_Core.md)** | LCEL, prompt templates, output parsers, streaming, batch processing |
| **Part 8** | ⚙️ **[LangChain RAG](Part_08_LangChain_RAG.md)** | Document loaders, text splitters, Chroma DB integration, conversational RAG |
| **Part 9** | 🤖 **[AI Agents & Tools](Part_09_AI_Agents_and_Tools.md)** | ReAct pattern, building an agent from scratch, custom LangChain tools |

### 🔬 Level 4 : Advanced Operations

| Focus Area | Topic & Code Link | What You'll Learn |
| :---: | :--- | :--- |
| **Part 10** | 🤗 **[Hugging Face Transformers](Part_10_Hugging_Face_Transformers.md)** | Open-source local models, pipelines, tokenizers, NER, zero-shot classification |
| **Part 11** | 🧩 **[Advanced Patterns](Part_11_Advanced_Patterns.md)** | Instructor (structured outputs), caching, prompt guardrails, cost optimization |

### 🚀 Level 5 : Real-World Applications

| Focus Area | Topic & Code Link | What You'll Learn |
| :---: | :--- | :--- |
| **Part 12** | 🌐 **[Building GenAI Applications](Part_12_Building_GenAI_Applications.md)** | FastAPI backend + LLM integration, Chat endpoints, Streaming Server-Sent Events |
| **Part 13** | 🏆 **[Capstone: Document Q&A System](Part_13_Capstone_Document_QA_System.md)** | **Full-Stack AI App**: Upload docs via web, conversational RAG chat, live streaming! |

---

## 🎯 Tutorial Format

No endless walls of theory. Each part follows a strict, hands-on methodology:

1. **Concept Explanation** — Digestible, visual-first, beginner-friendly theory
2. **Step-by-Step Code** — Clean, commented, production-ready examples
3. **Under the Hood** — Line-by-line breakdowns of why the pattern works
4. **Practice Exercises** — 5 targeted problems per module (Easy to Real-World levels). **_Solutions provided!_**

---

## 🛠️ Quick Start

Ready to dive in? Set up your workspace in 3 minutes:

```bash
# 1. Clone this repository!
git clone <your-repo-url>
cd GenAI_Tutorial

# 2. Create the sacred Python Virtual Environment
python -m venv venv

# Activate it:
# -> Windows:   venv\Scripts\activate
# -> Mac/Linux: source venv/bin/activate

# 3. Secure those Dependencies
pip install openai python-dotenv

# 4. Bind the API Key environment variable
echo OPENAI_API_KEY="sk-your-super-secret-key" > .env

# 5. Ignite Part 1! Let's build!
```

---
<div align="center">
  <p><i>Start coding and bring your ideas to life! Happy Building! 🚀</i></p>
</div>
