# Part 7: LangChain Core

---

## Lesson 7.1 — What Is LangChain?

### Learning Objectives

- Understand LangChain's purpose and architecture.
- Install and configure LangChain.
- Know when to use LangChain vs raw API calls.

### Concept Explanation

**LangChain** is the most popular framework for building applications with LLMs. It provides abstractions for common patterns — prompts, chains, agents, memory, retrieval — so you don't have to build everything from scratch.

#### Why LangChain?

| Without LangChain | With LangChain |
|-------------------|---------------|
| Manually manage message lists | Chat memory built-in |
| Write your own RAG pipeline | `RetrievalQA` chain |
| Parse outputs yourself | Output parsers |
| Chain calls with custom code | `RunnableSequence` |
| Build agents from scratch | Agent framework |

#### When NOT to Use LangChain

- Simple, single API calls → use `openai` directly
- You need maximum control → build custom pipelines
- Your team doesn't know it → stick with what you know

#### LangChain Architecture

```
┌────────────────────────────────────────────────┐
│                 Your Application                │
├────────────────────────────────────────────────┤
│                  LangChain                      │
│                                                 │
│  ┌─────────┐  ┌──────┐  ┌────────┐  ┌───────┐ │
│  │ Models   │  │Prompts│  │Chains  │  │Agents │ │
│  │(Chat/LLM)│  │      │  │(LCEL)  │  │       │ │
│  └─────────┘  └──────┘  └────────┘  └───────┘ │
│  ┌─────────┐  ┌──────┐  ┌────────┐            │
│  │Retrievers│  │Memory│  │Output  │            │
│  │(VectorDB)│  │      │  │Parsers │            │
│  └─────────┘  └──────┘  └────────┘            │
├────────────────────────────────────────────────┤
│  Integrations: OpenAI, Gemini, Chroma, etc.    │
└────────────────────────────────────────────────┘
```

### Step-by-Step Setup

```bash
pip install langchain langchain-openai langchain-core
```

#### Dependencies

| Package | Purpose |
|---------|---------|
| `langchain` | Core framework |
| `langchain-openai` | OpenAI integration |
| `langchain-core` | Base abstractions (Runnables, messages) |

### Step-by-Step Code

```python
# langchain_hello.py
import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

load_dotenv()

# Create a chat model
llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0.7,
)

# Simple invocation
response = llm.invoke("What is LangChain in one sentence?")
print(response.content)
print(f"\nType: {type(response)}")
print(f"Token usage: {response.usage_metadata}")
```

---

## Lesson 7.2 — Prompt Templates

### Learning Objectives

- Create reusable prompt templates with variables.
- Use `ChatPromptTemplate` for chat models.
- Combine system and user messages.

### Step-by-Step Code

```python
# prompt_templates.py
import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.7)


# ── Simple template ──

prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a {role} who explains topics in a {style} way."),
    ("user", "{question}"),
])

# Fill in the variables and invoke
chain = prompt | llm  # The | operator creates a chain (LCEL)

response = chain.invoke({
    "role": "Python expert",
    "style": "beginner-friendly",
    "question": "What is a list comprehension?",
})
print(response.content)


# ── Template with multiple examples (few-shot) ──

few_shot_prompt = ChatPromptTemplate.from_messages([
    ("system", "You classify customer feedback as POSITIVE, NEGATIVE, or NEUTRAL."),
    ("user", "Great product, love it!"),
    ("assistant", "POSITIVE"),
    ("user", "Terrible experience, never buying again."),
    ("assistant", "NEGATIVE"),
    ("user", "{feedback}"),
])

chain = few_shot_prompt | llm
result = chain.invoke({"feedback": "It's okay, nothing special."})
print(f"\nClassification: {result.content}")
```

#### Template Variable Types

```python
from langchain_core.prompts import ChatPromptTemplate

# Simple string variables
template = ChatPromptTemplate.from_messages([
    ("system", "You are {role}."),
    ("user", "{input}"),
])

# MessagesPlaceholder — for dynamic conversation history
from langchain_core.prompts import MessagesPlaceholder

template_with_history = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant."),
    MessagesPlaceholder("history"),  # ← Injects a list of messages
    ("user", "{input}"),
])
```

---

## Lesson 7.3 — LCEL (LangChain Expression Language)

### Learning Objectives

- Understand LCEL and the pipe operator.
- Build chains by composing components.
- Use `RunnablePassthrough` and `RunnableLambda`.

### Concept Explanation

**LCEL** is LangChain's way of composing components into pipelines using the `|` (pipe) operator. It's similar to Unix pipes.

```python
# Unix: cat file.txt | grep "error" | wc -l
# LCEL: prompt | model | parser
```

### Step-by-Step Code

```python
# lcel_basics.py
import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)


# ── Chain 1: Prompt → Model → String Parser ──

chain = (
    ChatPromptTemplate.from_messages([
        ("system", "You are a translator. Translate to {language}."),
        ("user", "{text}"),
    ])
    | llm
    | StrOutputParser()  # Extracts just the text string
)

result = chain.invoke({"language": "French", "text": "Hello, how are you?"})
print(f"Translation: {result}")
# "Bonjour, comment allez-vous ?"


# ── Chain 2: Using RunnablePassthrough ──

from langchain_core.runnables import RunnablePassthrough

# RunnablePassthrough passes input through unchanged
# Useful when you need the original input alongside processed data

summarize_chain = (
    ChatPromptTemplate.from_messages([
        ("system", "Summarize the text in exactly one sentence."),
        ("user", "{text}"),
    ])
    | llm
    | StrOutputParser()
)

# Build a chain that summarizes THEN analyzes
analysis_chain = (
    {"summary": summarize_chain, "original": RunnablePassthrough()}
    | ChatPromptTemplate.from_messages([
        ("system", "You are an editor."),
        ("user", "Original: {original}\nSummary: {summary}\n\nDoes this summary accurately capture the main idea? Why or why not?"),
    ])
    | llm
    | StrOutputParser()
)


# ── Chain 3: Using RunnableLambda for custom logic ──

from langchain_core.runnables import RunnableLambda


def word_count(text: str) -> str:
    """Custom function to count words."""
    return f"Word count: {len(text.split())}"


# A chain that generates text then counts words
generate_and_count = (
    ChatPromptTemplate.from_messages([
        ("user", "Write a short paragraph about {topic}."),
    ])
    | llm
    | StrOutputParser()
    | RunnableLambda(lambda text: {"text": text, "stats": word_count(text)})
)

result = generate_and_count.invoke({"topic": "coffee"})
print(f"\nText: {result['text'][:100]}...")
print(result["stats"])
```

---

## Lesson 7.4 — Output Parsers

### Learning Objectives

- Parse LLM outputs into structured Python objects.
- Use JSON, list, and Pydantic output parsers.

### Step-by-Step Code

```python
# output_parsers.py
import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser
from pydantic import BaseModel, Field

load_dotenv()
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)


# ── JSON Output Parser ──

json_parser = JsonOutputParser()

json_chain = (
    ChatPromptTemplate.from_messages([
        ("system",
         "Extract structured data from the text. "
         "Return JSON with: name, age, occupation, location. "
         "{format_instructions}"),
        ("user", "{text}"),
    ]).partial(format_instructions=json_parser.get_format_instructions())
    | llm
    | json_parser
)

result = json_chain.invoke({
    "text": "Hi, I'm Maria, 29, a data scientist working in Berlin."
})
print(f"Parsed: {result}")
# {'name': 'Maria', 'age': 29, 'occupation': 'data scientist', 'location': 'Berlin'}


# ── Pydantic Output Parser (type-safe!) ──

class MovieReview(BaseModel):
    """Structured movie review data."""
    title: str = Field(description="Movie title")
    rating: float = Field(description="Rating from 1.0 to 5.0")
    genre: str = Field(description="Primary genre")
    pros: list[str] = Field(description="Positive aspects")
    cons: list[str] = Field(description="Negative aspects")
    recommendation: bool = Field(description="Whether to recommend")


pydantic_parser = JsonOutputParser(pydantic_object=MovieReview)

review_chain = (
    ChatPromptTemplate.from_messages([
        ("system",
         "Analyze the movie review and extract structured data. "
         "{format_instructions}"),
        ("user", "{review}"),
    ]).partial(format_instructions=pydantic_parser.get_format_instructions())
    | llm
    | pydantic_parser
)

result = review_chain.invoke({
    "review": "Inception is a mind-bending thriller by Christopher Nolan. "
              "The visual effects are stunning and the plot keeps you guessing. "
              "However, it can be confusing on first watch and the emotional "
              "depth feels lacking. I'd rate it 4 out of 5 and definitely recommend it."
})
print(f"\nMovie: {result['title']}")
print(f"Rating: {result['rating']}/5")
print(f"Recommend: {result['recommendation']}")
print(f"Pros: {result['pros']}")
print(f"Cons: {result['cons']}")
```

---

## Lesson 7.5 — Streaming and Batch Processing

### Learning Objectives

- Stream LangChain responses.
- Process multiple inputs in batch.
- Handle async operations.

### Step-by-Step Code

```python
# streaming_and_batch.py
import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.7)

chain = (
    ChatPromptTemplate.from_messages([
        ("user", "Tell me a fun fact about {topic}. Keep it to 2 sentences."),
    ])
    | llm
    | StrOutputParser()
)


# ── Streaming ──

print("=== Streaming ===")
for chunk in chain.stream({"topic": "octopuses"}):
    print(chunk, end="", flush=True)
print()


# ── Batch processing ──

print("\n=== Batch ===")
topics = [
    {"topic": "the moon"},
    {"topic": "quantum physics"},
    {"topic": "ancient Rome"},
]

results = chain.batch(topics)
for topic, result in zip(topics, results):
    print(f"  {topic['topic']}: {result}")


# ── Async (for web applications) ──

import asyncio

async def async_demo():
    print("\n=== Async ===")
    result = await chain.ainvoke({"topic": "black holes"})
    print(f"  Async result: {result}")

    # Async streaming
    print("\n=== Async Streaming ===")
    async for chunk in chain.astream({"topic": "DNA"}):
        print(chunk, end="", flush=True)
    print()

asyncio.run(async_demo())
```

---

## Practice Problems — Part 7

### Problem 1 (Easy): Prompt Template Chain

**Task:** Create a LangChain chain that takes a `topic` and `audience` (e.g., "children", "experts") and generates an explanation.

<details>
<summary><strong>Solution</strong></summary>

```python
import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

chain = (
    ChatPromptTemplate.from_messages([
        ("system", "You are an expert educator. Adjust your explanation to the audience level."),
        ("user", "Explain {topic} for {audience}."),
    ])
    | ChatOpenAI(model="gpt-4o-mini", temperature=0.7)
    | StrOutputParser()
)

# Test with different audiences
for audience in ["5-year-olds", "high school students", "PhD researchers"]:
    print(f"\n=== For {audience} ===")
    result = chain.invoke({"topic": "neural networks", "audience": audience})
    print(result[:200] + "...")
```

</details>

---

### Problem 2 (Easy): Batch Translator

**Task:** Use LangChain batch processing to translate 5 sentences to Spanish simultaneously.

<details>
<summary><strong>Solution</strong></summary>

```python
import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

chain = (
    ChatPromptTemplate.from_messages([
        ("system", "Translate to Spanish. Return ONLY the translation."),
        ("user", "{text}"),
    ])
    | ChatOpenAI(model="gpt-4o-mini", temperature=0)
    | StrOutputParser()
)

sentences = [
    {"text": "Hello, how are you?"},
    {"text": "I love programming."},
    {"text": "Where is the nearest restaurant?"},
    {"text": "The weather is beautiful today."},
    {"text": "Thank you very much!"},
]

results = chain.batch(sentences)
for original, translated in zip(sentences, results):
    print(f"  EN: {original['text']}")
    print(f"  ES: {translated}\n")
```

</details>

---

### Problem 3 (Medium): Multi-Step Analysis Chain

**Task:** Build a LCEL chain that: (1) summarizes a text, (2) extracts key themes, (3) generates questions about the themes. Each step feeds into the next.

<details>
<summary><strong>Solution</strong></summary>

```python
import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

load_dotenv()
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.5)

# Step 1: Summarize
summarize = (
    ChatPromptTemplate.from_messages([
        ("system", "Summarize the text in 2-3 sentences."),
        ("user", "{text}"),
    ])
    | llm
    | StrOutputParser()
)

# Step 2: Extract themes
extract_themes = (
    ChatPromptTemplate.from_messages([
        ("system", "List the 3 main themes from this summary. One per line."),
        ("user", "{summary}"),
    ])
    | llm
    | StrOutputParser()
)

# Step 3: Generate questions
generate_questions = (
    ChatPromptTemplate.from_messages([
        ("system", "Generate one thought-provoking question for each theme."),
        ("user", "Themes:\n{themes}"),
    ])
    | llm
    | StrOutputParser()
)

# Full pipeline
def analyze(text: str) -> dict:
    summary = summarize.invoke({"text": text})
    themes = extract_themes.invoke({"summary": summary})
    questions = generate_questions.invoke({"themes": themes})
    return {"summary": summary, "themes": themes, "questions": questions}


text = """
Artificial intelligence is transforming healthcare. Machine learning algorithms 
can now detect diseases from medical images with accuracy rivaling doctors. 
Natural language processing helps analyze patient records for better diagnosis.
However, concerns about privacy, bias in training data, and the need for human 
oversight remain critical challenges. Regulatory frameworks are still evolving 
to keep pace with technological advancement.
"""

result = analyze(text)
print("📝 Summary:", result["summary"])
print("\n🎯 Themes:", result["themes"])
print("\n❓ Questions:", result["questions"])
```

</details>

---

### Problem 4 (Medium): Pydantic Output Parser

**Task:** Create a chain that analyzes a job posting and extracts structured data: title, company, salary range, required skills, experience level, location, remote status.

<details>
<summary><strong>Solution</strong></summary>

```python
import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser
from pydantic import BaseModel, Field

load_dotenv()


class JobPosting(BaseModel):
    title: str = Field(description="Job title")
    company: str = Field(description="Company name")
    salary_min: int = Field(description="Minimum salary in USD")
    salary_max: int = Field(description="Maximum salary in USD")
    required_skills: list[str] = Field(description="Required skills")
    experience_years: int = Field(description="Years of experience required")
    location: str = Field(description="Job location")
    is_remote: bool = Field(description="Whether remote work is available")


parser = JsonOutputParser(pydantic_object=JobPosting)

chain = (
    ChatPromptTemplate.from_messages([
        ("system", "Extract job posting data. {format_instructions}"),
        ("user", "{posting}"),
    ]).partial(format_instructions=parser.get_format_instructions())
    | ChatOpenAI(model="gpt-4o-mini", temperature=0)
    | parser
)

posting = """
Senior Python Developer at TechCorp
Location: San Francisco, CA (Remote OK)
Salary: $150,000 - $200,000

We're looking for an experienced Python developer with 5+ years of experience.
Must know: Python, FastAPI, PostgreSQL, Docker, AWS
Nice to have: Machine learning, Go, Kubernetes
"""

result = chain.invoke({"posting": posting})
print(f"Title: {result['title']}")
print(f"Company: {result['company']}")
print(f"Salary: ${result['salary_min']:,} - ${result['salary_max']:,}")
print(f"Skills: {', '.join(result['required_skills'])}")
print(f"Experience: {result['experience_years']}+ years")
print(f"Remote: {'Yes' if result['is_remote'] else 'No'}")
```

</details>

---

### Problem 5 (Real-World): Content Generation Pipeline

**Task:** Build a content generation pipeline that: takes a topic → generates an outline → writes each section → combines into a complete article. Use LCEL throughout.

<details>
<summary><strong>Solution</strong></summary>

```python
import os
import json
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser, JsonOutputParser

load_dotenv()
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.7)


# Step 1: Generate outline
outline_chain = (
    ChatPromptTemplate.from_messages([
        ("system",
         "Create an article outline. Return JSON with: "
         "title (string), sections (list of {heading, key_points (list)})."),
        ("user", "Topic: {topic}\nTarget audience: {audience}\nLength: {length}"),
    ])
    | llm
    | JsonOutputParser()
)

# Step 2: Write a single section
section_chain = (
    ChatPromptTemplate.from_messages([
        ("system",
         "Write a section of an article. Use clear, engaging prose. "
         "Include relevant examples. Do NOT include the heading — just the body text."),
        ("user",
         "Article title: {title}\n"
         "Section heading: {heading}\n"
         "Key points to cover: {key_points}\n"
         "Target audience: {audience}"),
    ])
    | llm
    | StrOutputParser()
)


def generate_article(topic: str, audience: str = "general", length: str = "medium") -> str:
    """Generate a complete article using a multi-step pipeline."""

    print(f"📋 Generating outline for '{topic}'...")
    outline = outline_chain.invoke({
        "topic": topic,
        "audience": audience,
        "length": length,
    })

    title = outline.get("title", topic)
    sections = outline.get("sections", [])
    print(f"   Title: {title}")
    print(f"   Sections: {len(sections)}")

    # Write each section
    article_parts = [f"# {title}\n"]

    for i, section in enumerate(sections):
        heading = section.get("heading", f"Section {i+1}")
        key_points = section.get("key_points", [])

        print(f"   ✍️ Writing: {heading}...")
        body = section_chain.invoke({
            "title": title,
            "heading": heading,
            "key_points": ", ".join(key_points) if key_points else "General overview",
            "audience": audience,
        })

        article_parts.append(f"\n## {heading}\n\n{body}")

    full_article = "\n".join(article_parts)
    print(f"✅ Article generated ({len(full_article)} chars)")
    return full_article


# Generate
article = generate_article(
    topic="Introduction to Vector Databases",
    audience="software developers new to AI",
    length="short (3-4 sections)",
)
print("\n" + "=" * 60)
print(article)
```

</details>

---

## Summary — Part 7

| Concept | Key Takeaway |
|---------|-------------|
| **LangChain** | Framework for building LLM apps with composable components |
| **ChatOpenAI** | LangChain's wrapper for OpenAI chat models |
| **ChatPromptTemplate** | Reusable prompts with `{variables}` and message roles |
| **LCEL** | Pipe operator (`\|`) composes components into chains |
| **StrOutputParser** | Extracts plain text from model responses |
| **JsonOutputParser** | Parses model output into Python dicts |
| **Pydantic parser** | Type-safe structured output with validation |
| **RunnablePassthrough** | Forwards input unchanged (useful in parallel chains) |
| **RunnableLambda** | Wraps custom Python functions as chain steps |
| **Batch/Stream** | `.batch()` for parallel, `.stream()` for real-time |

**Next:** In Part 8, you'll build **RAG with LangChain** — document loaders, text splitters, and retrieval chains.
