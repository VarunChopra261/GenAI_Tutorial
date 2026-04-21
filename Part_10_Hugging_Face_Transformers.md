# Part 10: Hugging Face Transformers

---

## Lesson 10.1 — Introduction to Hugging Face

### Learning Objectives

- Understand the Hugging Face ecosystem.
- Run AI models locally on your machine.
- Know when to use local models vs APIs.

### Concept Explanation

**Hugging Face** is the central hub for open-source AI. It provides:
- **Model Hub** — 500K+ pretrained models
- **Datasets** — 100K+ datasets
- **Transformers** — Library to run models locally
- **Inference API** — Run models via API without downloading

#### Local Models vs API Models

| | Local (Hugging Face) | API (OpenAI/Gemini) |
|---|---|---|
| **Cost** | Free (just compute) | Pay per token |
| **Privacy** | Data stays on your machine | Data sent to provider |
| **Speed** | Depends on hardware | Fast (cloud GPUs) |
| **Models** | Open-source only | Proprietary + open |
| **Quality** | Good to excellent | Typically best |
| **Setup** | Requires GPU for large models | Just an API key |
| **Best for** | Privacy-sensitive, offline, cost-sensitive | Production, quality-critical |

### Step-by-Step Setup

```bash
pip install transformers torch huggingface_hub
```

#### Dependencies

| Package | Purpose |
|---------|---------|
| `transformers` | Run AI models locally |
| `torch` | PyTorch deep learning framework (compute engine) |
| `huggingface_hub` | Download models and datasets |

### Step-by-Step Code

```python
# hf_intro.py
from transformers import pipeline

# The `pipeline` function is the easiest way to use Hugging Face models.
# It auto-downloads the model, tokenizer, and handles preprocessing.

# ── Sentiment Analysis ──
classifier = pipeline("sentiment-analysis")
result = classifier("I love learning about AI! This is amazing.")
print(f"Sentiment: {result}")
# [{'label': 'POSITIVE', 'score': 0.9998}]


# ── Text Generation ──
generator = pipeline("text-generation", model="gpt2")
result = generator("Once upon a time", max_length=50, num_return_sequences=1)
print(f"\nGenerated: {result[0]['generated_text']}")


# ── Summarization ──
summarizer = pipeline("summarization")
text = """
Artificial intelligence has transformed numerous industries in recent years.
From healthcare to finance, AI systems are being deployed to improve efficiency
and decision-making. Machine learning algorithms can now process vast amounts
of data in seconds, identifying patterns that would take humans much longer
to discover. However, challenges remain around AI safety, bias, and ethics.
"""
summary = summarizer(text, max_length=50, min_length=20)
print(f"\nSummary: {summary[0]['summary_text']}")
```

---

## Lesson 10.2 — Pipeline Tasks

### Learning Objectives

- Use pipelines for common NLP tasks.
- Understand available task types.

### Step-by-Step Code

```python
# hf_pipelines.py
from transformers import pipeline

# ── Named Entity Recognition (NER) ──
ner = pipeline("ner", grouped_entities=True)
result = ner("Apple CEO Tim Cook announced a new product at their Cupertino headquarters yesterday.")
print("=== NER ===")
for entity in result:
    print(f"  {entity['entity_group']:10s} | {entity['word']:20s} | score: {entity['score']:.3f}")


# ── Question Answering ──
qa = pipeline("question-answering")
context = """
Python was created by Guido van Rossum and first released in 1991.
It emphasizes code readability and has a large standard library.
Python supports multiple paradigms including procedural, object-oriented, and functional programming.
"""
result = qa(question="Who created Python?", context=context)
print(f"\n=== QA ===")
print(f"  Answer: {result['answer']} (score: {result['score']:.3f})")


# ── Zero-Shot Classification ──
classifier = pipeline("zero-shot-classification")
result = classifier(
    "I need to change my flight booking from next Tuesday to Thursday",
    candidate_labels=["travel", "cooking", "sports", "technology"],
)
print(f"\n=== Zero-Shot Classification ===")
for label, score in zip(result["labels"], result["scores"]):
    print(f"  {label:15s} {score:.3f}")


# ── Translation ──
translator = pipeline("translation", model="Helsinki-NLP/opus-mt-en-fr")
result = translator("Hello, how are you today?")
print(f"\n=== Translation ===")
print(f"  {result[0]['translation_text']}")


# ── Fill-Mask (Predict missing words) ──
fill_mask = pipeline("fill-mask")
result = fill_mask("Python is a <mask> programming language.")
print(f"\n=== Fill Mask ===")
for r in result[:3]:
    print(f"  '{r['token_str']}' — score: {r['score']:.3f}")
```

#### Available Pipeline Tasks

| Task | Description | Example Model |
|------|-----------|--------------|
| `sentiment-analysis` | Classify text sentiment | `distilbert-base-uncased-finetuned-sst-2-english` |
| `text-generation` | Generate text | `gpt2`, `meta-llama/Llama-3` |
| `summarization` | Summarize long text | `facebook/bart-large-cnn` |
| `ner` | Named Entity Recognition | `dbmdz/bert-large-cased-finetuned-conll03` |
| `question-answering` | Answer from context | `deepset/roberta-base-squad2` |
| `translation` | Translate between languages | `Helsinki-NLP/opus-mt-en-fr` |
| `zero-shot-classification` | Classify without training | `facebook/bart-large-mnli` |
| `fill-mask` | Predict masked words | `bert-base-uncased` |
| `text2text-generation` | General text-to-text | `google/flan-t5-base` |
| `feature-extraction` | Get embeddings | `sentence-transformers/all-MiniLM-L6-v2` |

---

## Lesson 10.3 — Working with Models and Tokenizers Directly

### Learning Objectives

- Understand model + tokenizer architecture.
- Load models manually for more control.
- Work with tokens and attention.

### Step-by-Step Code

```python
# model_and_tokenizer.py
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch

# ── Load model and tokenizer separately ──
model_name = "distilbert-base-uncased-finetuned-sst-2-english"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSequenceClassification.from_pretrained(model_name)


# ── Tokenize text ──
text = "I absolutely love this tutorial!"
tokens = tokenizer(text, return_tensors="pt")  # pt = PyTorch tensors

print("=== Tokenization ===")
print(f"Input IDs: {tokens['input_ids']}")
print(f"Attention mask: {tokens['attention_mask']}")
print(f"Decoded: {tokenizer.decode(tokens['input_ids'][0])}")

# See individual tokens
token_ids = tokens['input_ids'][0].tolist()
for tid in token_ids:
    print(f"  Token ID {tid:6d} → '{tokenizer.decode([tid])}'")


# ── Run inference ──
with torch.no_grad():  # No gradient computation needed for inference
    outputs = model(**tokens)

# Convert logits to probabilities
probs = torch.softmax(outputs.logits, dim=-1)
labels = model.config.id2label

print(f"\n=== Prediction ===")
for i, prob in enumerate(probs[0]):
    print(f"  {labels[i]:10s}: {prob:.4f}")
```

---

## Lesson 10.4 — Text Generation with Local Models

### Step-by-Step Code

```python
# local_generation.py
from transformers import pipeline, AutoTokenizer, AutoModelForCausalLM

# ── Method 1: Pipeline (easy) ──
generator = pipeline(
    "text-generation",
    model="gpt2",
    device=-1,  # -1 = CPU, 0 = first GPU
)

result = generator(
    "The future of artificial intelligence is",
    max_new_tokens=50,
    temperature=0.7,
    do_sample=True,
    top_p=0.9,
)
print("Pipeline:", result[0]["generated_text"])


# ── Method 2: Manual (more control) ──
model_name = "gpt2"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name)

# Set pad token (GPT-2 doesn't have one by default)
tokenizer.pad_token = tokenizer.eos_token

prompt = "Python is a programming language that"
inputs = tokenizer(prompt, return_tensors="pt")

outputs = model.generate(
    **inputs,
    max_new_tokens=50,
    temperature=0.7,
    do_sample=True,
    top_p=0.9,
    repetition_penalty=1.2,  # Avoid repetitive text
)

generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
print(f"\nManual: {generated_text}")
```

---

## Lesson 10.5 — Sentence Embeddings with Hugging Face

### Step-by-Step Code

```python
# hf_embeddings.py
from transformers import pipeline
import numpy as np


# ── Method 1: Using pipeline ──

embedder = pipeline(
    "feature-extraction",
    model="sentence-transformers/all-MiniLM-L6-v2",
)

texts = [
    "Python is a programming language",
    "Java is used for enterprise apps",
    "I love eating pizza",
]

# Get embeddings (mean pooling over tokens)
embeddings = []
for text in texts:
    result = embedder(text)
    # Mean pool: average all token embeddings
    embedding = np.mean(result[0], axis=0)
    embeddings.append(embedding)

# Compare similarities
def cosine_sim(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))

print("=== Similarity Matrix ===")
for i in range(len(texts)):
    for j in range(i+1, len(texts)):
        sim = cosine_sim(embeddings[i], embeddings[j])
        print(f"  {sim:.3f}  '{texts[i]}' ↔ '{texts[j]}'")
```

---

## Practice Problems — Part 10

### Problem 1 (Easy): Multi-Task NLP

**Task:** Use Hugging Face pipelines to perform sentiment analysis, NER, and summarization on the same text.

<details>
<summary><strong>Solution</strong></summary>

```python
from transformers import pipeline

text = """
Elon Musk announced that Tesla would open a new factory in Berlin, Germany
next year. The $5 billion investment is expected to create 10,000 jobs.
Industry analysts are optimistic about the move, calling it a strategic
decision that could boost Tesla's European market share significantly.
"""

# Sentiment
sentiment = pipeline("sentiment-analysis")
print("Sentiment:", sentiment(text[:500]))

# NER
ner = pipeline("ner", grouped_entities=True)
entities = ner(text)
print("\nEntities:")
for e in entities:
    print(f"  {e['entity_group']:10s} {e['word']}")

# Summary
summarizer = pipeline("summarization")
summary = summarizer(text, max_length=40, min_length=15)
print(f"\nSummary: {summary[0]['summary_text']}")
```

</details>

---

### Problem 2 (Easy): Zero-Shot Text Classifier

**Task:** Build a zero-shot classifier that categorizes support tickets into: `billing`, `technical`, `account`, `feature_request`.

<details>
<summary><strong>Solution</strong></summary>

```python
from transformers import pipeline

classifier = pipeline("zero-shot-classification")

tickets = [
    "I was charged twice for my subscription",
    "The app crashes when I upload images",
    "How do I change my email address?",
    "It would be great if you added dark mode",
    "My payment didn't go through",
]

labels = ["billing", "technical", "account", "feature_request"]

for ticket in tickets:
    result = classifier(ticket, candidate_labels=labels)
    top = result["labels"][0]
    score = result["scores"][0]
    print(f"  [{top:17s} {score:.2f}] {ticket}")
```

</details>

---

### Problem 3 (Medium): Custom Text Generator

**Task:** Create a text generator class that loads GPT-2, supports configurable generation parameters, and provides a clean interface.

<details>
<summary><strong>Solution</strong></summary>

```python
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch


class LocalTextGenerator:
    def __init__(self, model_name: str = "gpt2"):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(model_name)
        self.tokenizer.pad_token = self.tokenizer.eos_token

    def generate(self, prompt: str, max_tokens: int = 100, temperature: float = 0.7,
                 top_p: float = 0.9, num_sequences: int = 1) -> list[str]:
        inputs = self.tokenizer(prompt, return_tensors="pt")
        
        outputs = self.model.generate(
            **inputs,
            max_new_tokens=max_tokens,
            temperature=temperature,
            do_sample=True,
            top_p=top_p,
            num_return_sequences=num_sequences,
            repetition_penalty=1.2,
        )
        
        results = []
        for output in outputs:
            text = self.tokenizer.decode(output, skip_special_tokens=True)
            results.append(text)
        return results


gen = LocalTextGenerator()
results = gen.generate("The best way to learn programming is", max_tokens=50, num_sequences=2)
for i, r in enumerate(results):
    print(f"\n--- Version {i+1} ---")
    print(r)
```

</details>

---

### Problem 4 (Medium): Document Similarity Ranker

**Task:** Use Hugging Face embeddings to build a document similarity ranker that takes a query and ranks documents by relevance.

<details>
<summary><strong>Solution</strong></summary>

```python
from transformers import pipeline
import numpy as np


class SimilarityRanker:
    def __init__(self):
        self.embedder = pipeline("feature-extraction", model="sentence-transformers/all-MiniLM-L6-v2")
        self.documents = []
        self.embeddings = []

    def add_documents(self, docs: list[str]):
        for doc in docs:
            embedding = np.mean(self.embedder(doc)[0], axis=0)
            self.documents.append(doc)
            self.embeddings.append(embedding)

    def rank(self, query: str, top_k: int = 3) -> list[dict]:
        query_emb = np.mean(self.embedder(query)[0], axis=0)
        
        scores = []
        for i, doc_emb in enumerate(self.embeddings):
            sim = float(np.dot(query_emb, doc_emb) / 
                       (np.linalg.norm(query_emb) * np.linalg.norm(doc_emb)))
            scores.append({"document": self.documents[i], "score": sim})
        
        scores.sort(key=lambda x: x["score"], reverse=True)
        return scores[:top_k]


ranker = SimilarityRanker()
ranker.add_documents([
    "How to train a neural network from scratch",
    "Best recipes for Italian pasta",
    "Introduction to Python programming",
    "Understanding gradient descent optimization",
    "How to grow tomatoes in your garden",
])

results = ranker.rank("machine learning tutorial")
for r in results:
    print(f"  [{r['score']:.3f}] {r['document']}")
```

</details>

---

### Problem 5 (Real-World): Offline NLP Pipeline

**Task:** Build a complete offline NLP pipeline that: reads a text file, performs sentiment analysis, extracts entities, generates a summary, and saves results to JSON — all without internet (using cached models).

<details>
<summary><strong>Solution</strong></summary>

```python
import json
from pathlib import Path
from transformers import pipeline


class OfflineNLPPipeline:
    """Complete NLP pipeline using local models."""

    def __init__(self):
        print("Loading models...")
        self.sentiment = pipeline("sentiment-analysis")
        self.ner = pipeline("ner", grouped_entities=True)
        self.summarizer = pipeline("summarization")
        print("All models loaded!")

    def analyze(self, text: str) -> dict:
        # Sentiment (use first 512 tokens)
        sent = self.sentiment(text[:512])[0]

        # NER
        entities = self.ner(text[:512])
        entity_list = [{"text": e["word"], "type": e["entity_group"], "score": float(e["score"])} for e in entities]

        # Summary (needs at least 50 words)
        if len(text.split()) > 50:
            summary = self.summarizer(text[:1024], max_length=80, min_length=20)[0]["summary_text"]
        else:
            summary = text

        return {
            "sentiment": {"label": sent["label"], "score": float(sent["score"])},
            "entities": entity_list,
            "summary": summary,
            "stats": {"characters": len(text), "words": len(text.split())},
        }

    def analyze_file(self, file_path: str, output_path: str = None) -> dict:
        text = Path(file_path).read_text(encoding="utf-8")
        result = self.analyze(text)

        if output_path is None:
            output_path = str(Path(file_path).with_suffix(".analysis.json"))

        with open(output_path, "w") as f:
            json.dump(result, f, indent=2)

        print(f"Analysis saved to {output_path}")
        return result


# Usage:
# nlp = OfflineNLPPipeline()
# result = nlp.analyze("Tesla stock surged 15% after Elon Musk announced record quarterly earnings.")
# print(json.dumps(result, indent=2))
```

</details>

---

## Summary — Part 10

| Concept | Key Takeaway |
|---------|-------------|
| **Hugging Face Hub** | 500K+ open-source models for every NLP task |
| **pipeline()** | Easiest way to use models — handles everything automatically |
| **Tokenizer** | Converts text to token IDs the model understands |
| **Model** | The neural network that processes tokens |
| **Local vs API** | Local = free + private; API = easy + best quality |
| **Zero-shot** | Classify without training data using `zero-shot-classification` |
| **Embeddings** | `sentence-transformers` for high-quality local embeddings |
| **GPT-2** | Small text generation model you can run locally |

**Next:** In Part 11, you'll learn **Advanced Patterns** — streaming, caching, guardrails, structured output with Instructor, and multi-model routing.
