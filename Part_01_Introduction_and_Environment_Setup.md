# Part 1: Introduction to Generative AI & Environment Setup

---

## Lesson 1.1 — What Is Generative AI?

### Learning Objectives

- Understand what Generative AI is and why it matters.
- Know the key terminology: LLMs, tokens, prompts, completions.
- Understand the transformer architecture at a high level.

### Concept Explanation

#### The Big Picture

**Generative AI** refers to AI systems that can create new content — text, images, code, audio — based on patterns learned from training data.

| Traditional AI | Generative AI |
|---------------|--------------|
| Classifies inputs ("is this spam?") | Generates outputs ("write an email") |
| Predefined rules/categories | Creates novel content |
| Example: spam filter | Example: ChatGPT |

#### Large Language Models (LLMs)

An **LLM** is a neural network trained on massive amounts of text. It predicts the next word (token) given the previous context.

```
Input:  "The capital of France is"
Output: " Paris"  ← The model predicts the most likely next word
```

**Key insight:** LLMs don't "understand" language — they are sophisticated pattern-matching machines trained on trillions of words. But the patterns they learn are so rich that their outputs appear intelligent.

#### How LLMs Work (Simplified)

```
┌────────────────────────────────────────────────────┐
│                 TRANSFORMER MODEL                   │
│                                                     │
│  Input Text ──→ [Tokenizer] ──→ Token IDs           │
│                                                     │
│  Token IDs  ──→ [Attention Layers] ──→ Patterns     │
│                 (self-attention learns which words   │
│                  relate to which other words)        │
│                                                     │
│  Patterns   ──→ [Prediction Head] ──→ Next Token    │
│                                                     │
│  Repeat until: stop token or max length reached     │
└────────────────────────────────────────────────────┘
```

#### Key Terminology

| Term | Definition | Example |
|------|-----------|---------|
| **Prompt** | The input text you send to the model | "Explain quantum computing simply" |
| **Completion** | The model's generated response | "Quantum computing uses qubits..." |
| **Token** | A chunk of text (roughly ¾ of a word) | "Hello" = 1 token, "extraordinary" = 3 tokens |
| **Context window** | Max tokens the model can process at once | GPT-4o: 128K tokens |
| **Temperature** | Controls randomness (0 = deterministic, 2 = very random) | 0.7 (balanced) |
| **System prompt** | Instructions that define the model's behavior | "You are a helpful Python tutor" |
| **Fine-tuning** | Training the model further on your own data | Custom customer support model |
| **RAG** | Retrieval-Augmented Generation — feeding external data to the model | Querying your company's docs |
| **Embedding** | A numerical vector representing the meaning of text | [0.12, -0.34, 0.56, ...] |
| **Hallucination** | When the model confidently generates false information | "Python was invented in 2005" |

#### Major LLM Providers

| Provider | Models | Strengths |
|----------|--------|-----------|
| **OpenAI** | GPT-4o, GPT-4o-mini, o1, o3 | Best all-around, largest ecosystem |
| **Google** | Gemini 2.0, Gemini 1.5 Pro | Multimodal, long context (1M+ tokens) |
| **Anthropic** | Claude 3.5 Sonnet, Claude 3 Opus | Best at following instructions, safety |
| **Meta** | Llama 3.x (open source) | Run locally, fine-tune freely |
| **Mistral** | Mistral, Mixtral (open source) | Fast, efficient, open-weight |

---

## Lesson 1.2 — Environment Setup

### Learning Objectives

- Set up a Python environment for GenAI development.
- Install required packages.
- Configure API keys securely.

### Step-by-Step Setup

#### Step 1: Create a Project Directory

```bash
mkdir GenAI_Projects
cd GenAI_Projects
```

#### Step 2: Create a Virtual Environment

```bash
# Create virtual environment
python -m venv venv

# Activate it
# On Windows:
venv\Scripts\activate
# On macOS/Linux:
source venv/bin/activate
```

> **Always use a virtual environment.** It isolates your project's packages from other projects and your system Python.

#### Step 3: Install Core Packages

```bash
pip install openai python-dotenv
```

#### Dependency: openai

| | |
|---|---|
| **Purpose** | Official Python SDK for the OpenAI API |
| **Installation** | `pip install openai` |
| **Basic usage** | Create a client, call `chat.completions.create()` |
| **Docs** | https://platform.openai.com/docs |

#### Dependency: python-dotenv

| | |
|---|---|
| **Purpose** | Load environment variables from a `.env` file |
| **Installation** | `pip install python-dotenv` |
| **Basic usage** | Store API keys in `.env`, load with `load_dotenv()` |
| **Why needed** | Keeps secrets out of your code (never hardcode API keys!) |

#### Step 4: Get Your API Key

1. Go to https://platform.openai.com/api-keys
2. Click **"Create new secret key"**
3. Copy the key (you'll only see it once!)

#### Step 5: Create a `.env` File

```env
# .env — NEVER commit this to git!
OPENAI_API_KEY=sk-proj-your-api-key-here
```

**Add to `.gitignore`:**

```
.env
venv/
__pycache__/
```

> **CRITICAL SECURITY RULE:** Never hardcode API keys in your Python files. Never commit `.env` to git. If a key is exposed, revoke it immediately from the provider's dashboard.

#### Step 6: Verify the Setup

```python
# test_setup.py
import os
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# Verify the key is loaded
api_key = os.getenv("OPENAI_API_KEY")

if api_key and api_key.startswith("sk-"):
    print("✅ API key loaded successfully!")
    print(f"   Key preview: {api_key[:8]}...{api_key[-4:]}")
else:
    print("❌ API key not found. Check your .env file.")
```

---

## Lesson 1.3 — Your First API Call

### Learning Objectives

- Make a basic chat completion request.
- Understand the request/response structure.
- Know what each parameter does.

### Step-by-Step Code

```python
# first_call.py
# Your first LLM API call

import os
from dotenv import load_dotenv
from openai import OpenAI

# Load API key from .env
load_dotenv()

# Create an OpenAI client
# It automatically reads OPENAI_API_KEY from environment
client = OpenAI()

# Make a chat completion request
response = client.chat.completions.create(
    model="gpt-4o-mini",         # Which model to use
    messages=[                    # The conversation history
        {
            "role": "system",     # System message: sets behavior
            "content": "You are a helpful assistant that explains concepts simply.",
        },
        {
            "role": "user",       # User message: the actual question
            "content": "What is an API? Explain in 2 sentences.",
        },
    ],
    temperature=0.7,              # Creativity level (0-2)
    max_tokens=150,               # Maximum response length
)

# Extract the response text
answer = response.choices[0].message.content
print(answer)
```

**Expected output:**

```
An API (Application Programming Interface) is a set of rules that allows
different software programs to communicate with each other. Think of it as
a waiter in a restaurant — you tell the waiter what you want, the waiter
tells the kitchen, and then brings your food back to you.
```

### Code Explanation

| Element | Purpose |
|---------|---------|
| `load_dotenv()` | Reads `.env` file and sets environment variables |
| `OpenAI()` | Creates a client; auto-reads `OPENAI_API_KEY` from environment |
| `model="gpt-4o-mini"` | Specifies which model (fast + cheap) |
| `messages=[...]` | The conversation as a list of role/content dicts |
| `"role": "system"` | Invisible instruction to the model |
| `"role": "user"` | The user's message |
| `temperature=0.7` | 0 = same answer every time, higher = more creative |
| `max_tokens=150` | Caps the response length |
| `response.choices[0].message.content` | Extracts the text from the response object |

### Understanding the Message Roles

```python
messages = [
    # SYSTEM: You are... (invisible directive — sets personality & rules)
    {"role": "system", "content": "You are a Python expert. Be concise."},

    # USER: The human's input
    {"role": "user", "content": "What is a list comprehension?"},

    # ASSISTANT: Model's previous response (used for multi-turn conversations)
    {"role": "assistant", "content": "A list comprehension is a concise way..."},

    # USER: Follow-up
    {"role": "user", "content": "Give me an example."},
]
```

| Role | Who | Purpose |
|------|-----|---------|
| `system` | Developer (you) | Set behavior rules, personality, constraints |
| `user` | End user | The actual question or request |
| `assistant` | The model | Previous responses (for conversation context) |

---

## Lesson 1.4 — Understanding Tokens and Costs

### Learning Objectives

- Understand what tokens are and how they affect cost.
- Count tokens before sending a request.
- Estimate API costs.

### Concept Explanation

#### What Are Tokens?

Tokens are chunks of text that the model processes. They're neither words nor characters — they're somewhere in between.

```python
# Examples of tokenization
"Hello"              →  1 token
"Hello, world!"      →  3 tokens
"extraordinary"      →  3 tokens  (extra + ordin + ary)
"ChatGPT is great"   →  4 tokens
"こんにちは"           →  3 tokens  (non-English uses more tokens)
```

**Rule of thumb:** 1 token ≈ ¾ of a word, or about 4 characters in English.

#### Token Flow

```
Your prompt     [Input tokens  → you pay per input token]
                    ↓
              LLM processes
                    ↓
Model response  [Output tokens → you pay per output token]
```

#### Pricing (as of 2025)

| Model | Input Price | Output Price | Best For |
|-------|-----------|-------------|----------|
| `gpt-4o-mini` | $0.15/1M tokens | $0.60/1M tokens | Most tasks (fast + cheap) |
| `gpt-4o` | $2.50/1M tokens | $10.00/1M tokens | Complex reasoning |
| `o1` | $15.00/1M tokens | $60.00/1M tokens | Math, science, coding |

> **Tip:** Always start with `gpt-4o-mini`. It's 100x cheaper than `gpt-4o` and handles most tasks well. Only upgrade when you need better quality.

### Step-by-Step Code

```python
# token_counting.py
# Understanding the response object and token usage

import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI()

response = client.chat.completions.create(
    model="gpt-4o-mini",
    messages=[
        {"role": "user", "content": "What is Python?"},
    ],
    max_tokens=100,
)

# The response object contains rich metadata
print("=== Response Content ===")
print(response.choices[0].message.content)

print("\n=== Token Usage ===")
print(f"Input tokens:  {response.usage.prompt_tokens}")
print(f"Output tokens: {response.usage.completion_tokens}")
print(f"Total tokens:  {response.usage.total_tokens}")

print("\n=== Cost Estimate (gpt-4o-mini) ===")
input_cost = response.usage.prompt_tokens * (0.15 / 1_000_000)
output_cost = response.usage.completion_tokens * (0.60 / 1_000_000)
total_cost = input_cost + output_cost
print(f"Estimated cost: ${total_cost:.6f}")

print("\n=== Model Info ===")
print(f"Model used: {response.model}")
print(f"Finish reason: {response.choices[0].finish_reason}")
```

**Output:**

```
=== Response Content ===
Python is a high-level, interpreted programming language...

=== Token Usage ===
Input tokens:  11
Output tokens: 87
Total tokens:  98

=== Cost Estimate (gpt-4o-mini) ===
Estimated cost: $0.000054

=== Model Info ===
Model used: gpt-4o-mini-2024-07-18
Finish reason: stop
```

#### Finish Reasons

| Reason | Meaning |
|--------|---------|
| `stop` | Model finished naturally |
| `length` | Hit `max_tokens` limit (response was cut off) |
| `content_filter` | Content was blocked by safety filters |
| `tool_calls` | Model wants to call a function/tool |

---

## Lesson 1.5 — Temperature and Model Parameters

### Learning Objectives

- Understand how temperature affects output.
- Know when to use low vs high temperature.
- Understand other important parameters.

### Step-by-Step Code

```python
# temperature_demo.py
# See how temperature affects the output

import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI()


def generate_with_temperature(prompt: str, temp: float, n: int = 3) -> list[str]:
    """Generate multiple responses at a given temperature."""
    results = []
    for _ in range(n):
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}],
            temperature=temp,
            max_tokens=50,
        )
        results.append(response.choices[0].message.content.strip())
    return results


prompt = "Name a color."

# Temperature = 0: Nearly identical responses
print("=== Temperature 0.0 (Deterministic) ===")
for r in generate_with_temperature(prompt, temp=0.0):
    print(f"  → {r}")

# Temperature = 1.0: Varied responses
print("\n=== Temperature 1.0 (Creative) ===")
for r in generate_with_temperature(prompt, temp=1.0):
    print(f"  → {r}")

# Temperature = 2.0: Wild, sometimes incoherent
print("\n=== Temperature 2.0 (Very Random) ===")
for r in generate_with_temperature(prompt, temp=2.0):
    print(f"  → {r}")
```

**Expected output:**

```
=== Temperature 0.0 (Deterministic) ===
  → Blue.
  → Blue.
  → Blue.

=== Temperature 1.0 (Creative) ===
  → Cerulean.
  → Emerald green.
  → Lavender.

=== Temperature 2.0 (Very Random) ===
  → Bismuth-tinted coral?
  → Viridescent chartreuse with...
  → The ineffable hue of static
```

#### When to Use Which Temperature

| Temperature | Behavior | Best For |
|-------------|----------|----------|
| **0.0** | Same output every time | Code generation, factual Q&A, data extraction |
| **0.3–0.5** | Mostly consistent, slight variation | Summarization, translation |
| **0.7** | Balanced creativity (default) | General chat, explanations |
| **1.0–1.5** | Very creative, diverse | Brainstorming, creative writing |
| **2.0** | Chaotic, often incoherent | Almost never useful |

#### Other Important Parameters

```python
response = client.chat.completions.create(
    model="gpt-4o-mini",
    messages=[{"role": "user", "content": "Tell me a joke"}],

    # ── Sampling Parameters ──
    temperature=0.7,        # Randomness (0-2)
    top_p=1.0,              # Nucleus sampling (alternative to temperature)
    frequency_penalty=0.0,  # Penalize repeated tokens (-2.0 to 2.0)
    presence_penalty=0.0,   # Encourage new topics (-2.0 to 2.0)

    # ── Output Parameters ──
    max_tokens=500,         # Max response length
    n=1,                    # Number of completions to generate
    stop=["\n\n"],          # Stop generating at this sequence

    # ── Advanced ──
    seed=42,                # For reproducible outputs (with temperature=0)
)
```

| Parameter | Range | Effect |
|-----------|-------|--------|
| `temperature` | 0–2 | Higher = more random |
| `top_p` | 0–1 | Only consider tokens in the top P probability mass |
| `frequency_penalty` | -2 to 2 | Positive = avoid repeating words |
| `presence_penalty` | -2 to 2 | Positive = talk about new topics |
| `max_tokens` | 1–model max | Caps response length |
| `seed` | any int | Makes output reproducible (with temp=0) |
| `stop` | list of strings | Stop generating when these sequences appear |

> **Tip:** Don't set both `temperature` and `top_p`. Use one or the other. Most developers only use `temperature`.

---

## Lesson 1.6 — Error Handling and Best Practices

### Learning Objectives

- Handle common API errors gracefully.
- Implement retries for transient failures.
- Follow cost-saving best practices.

### Step-by-Step Code

```python
# robust_client.py
# Production-ready OpenAI client with error handling

import os
import time
from dotenv import load_dotenv
from openai import OpenAI, APIError, RateLimitError, APIConnectionError

load_dotenv()
client = OpenAI()


def chat(
    prompt: str,
    system: str = "You are a helpful assistant.",
    model: str = "gpt-4o-mini",
    temperature: float = 0.7,
    max_tokens: int = 500,
    max_retries: int = 3,
) -> str:
    """
    Send a chat completion request with automatic retry logic.

    Args:
        prompt: The user's message
        system: System instructions
        model: Model to use
        temperature: Creativity level
        max_tokens: Maximum response length
        max_retries: Number of retry attempts for transient errors

    Returns:
        The model's response text

    Raises:
        Exception: If all retries are exhausted
    """
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": prompt},
    ]

    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
            )
            return response.choices[0].message.content

        except RateLimitError:
            # Too many requests — wait and retry
            wait_time = 2 ** attempt  # Exponential backoff: 1s, 2s, 4s
            print(f"⏳ Rate limited. Retrying in {wait_time}s... (attempt {attempt + 1})")
            time.sleep(wait_time)

        except APIConnectionError:
            # Network issue — retry
            print(f"🔌 Connection error. Retrying... (attempt {attempt + 1})")
            time.sleep(1)

        except APIError as e:
            # Server error (5xx) — retry
            if e.status_code and e.status_code >= 500:
                print(f"🔥 Server error ({e.status_code}). Retrying...")
                time.sleep(2)
            else:
                # Client error (4xx) — don't retry
                raise

    raise Exception(f"Failed after {max_retries} retries")


# Usage
if __name__ == "__main__":
    answer = chat("What are the 3 laws of thermodynamics? Be brief.")
    print(answer)
```

#### Common Errors

| Error | Cause | Fix |
|-------|-------|-----|
| `AuthenticationError` | Invalid API key | Check `.env` file and key validity |
| `RateLimitError` | Too many requests per minute | Implement exponential backoff |
| `APIConnectionError` | Network issues | Check internet; retry |
| `BadRequestError` | Invalid parameters | Check model name, message format |
| `InsufficientQuotaError` | Billing limit reached | Add payment method or increase limit |

#### Best Practices Checklist

- [ ] Never hardcode API keys — use `.env` + `python-dotenv`
- [ ] Start with `gpt-4o-mini` — upgrade only when needed
- [ ] Set `max_tokens` to avoid runaway costs
- [ ] Use `temperature=0` for deterministic tasks
- [ ] Implement retry logic with exponential backoff
- [ ] Log token usage for cost monitoring
- [ ] Cache identical requests to avoid duplicate API calls
- [ ] Use system messages to constrain behavior

---

## Practice Problems — Part 1

### Problem 1 (Easy): Basic Setup Verification

**Task:** Create a script that loads your API key, makes a simple request asking the model for the current year, and prints both the response and the token usage.

<details>
<summary><strong>Solution</strong></summary>

```python
import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI()

response = client.chat.completions.create(
    model="gpt-4o-mini",
    messages=[
        {"role": "user", "content": "What year is it? Reply with just the number."},
    ],
    temperature=0,
    max_tokens=10,
)

print(f"Response: {response.choices[0].message.content}")
print(f"Tokens used: {response.usage.total_tokens}")
```

**Explanation:**
- `temperature=0` ensures a consistent answer.
- `max_tokens=10` is low because we only need a short answer.
- `response.usage.total_tokens` shows the total tokens consumed.

</details>

---

### Problem 2 (Easy): Multi-Turn Conversation

**Task:** Create a script that simulates a 3-turn conversation where the model remembers context. Ask about a topic, ask a follow-up, and then ask for a summary.

<details>
<summary><strong>Solution</strong></summary>

```python
import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI()

# Build conversation turn by turn
messages = [
    {"role": "system", "content": "You are a concise science tutor."},
]

# Turn 1
messages.append({"role": "user", "content": "What is photosynthesis?"})
r1 = client.chat.completions.create(model="gpt-4o-mini", messages=messages, max_tokens=100)
assistant_reply_1 = r1.choices[0].message.content
messages.append({"role": "assistant", "content": assistant_reply_1})
print(f"Turn 1: {assistant_reply_1}\n")

# Turn 2 (follow-up — model remembers Turn 1)
messages.append({"role": "user", "content": "What's the chemical equation for it?"})
r2 = client.chat.completions.create(model="gpt-4o-mini", messages=messages, max_tokens=100)
assistant_reply_2 = r2.choices[0].message.content
messages.append({"role": "assistant", "content": assistant_reply_2})
print(f"Turn 2: {assistant_reply_2}\n")

# Turn 3 (summary)
messages.append({"role": "user", "content": "Summarize our conversation in one sentence."})
r3 = client.chat.completions.create(model="gpt-4o-mini", messages=messages, max_tokens=100)
print(f"Turn 3: {r3.choices[0].message.content}")
```

**Explanation:**
- Each turn adds both the user's message and the assistant's reply to `messages`.
- The model sees the full conversation history on every call — this is how it "remembers."
- Context is not stored on OpenAI's servers. You must send it every time.

</details>

---

### Problem 3 (Medium): Temperature Comparison

**Task:** Write a function that sends the same creative prompt ("Write a one-line poem about the moon") at temperatures 0.0, 0.7, and 1.5, getting 3 samples at each. Print the results grouped by temperature.

<details>
<summary><strong>Solution</strong></summary>

```python
import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI()


def compare_temperatures(prompt: str, temperatures: list[float], samples: int = 3):
    """Compare model outputs across different temperatures."""
    for temp in temperatures:
        print(f"\n=== Temperature {temp} ===")
        for i in range(samples):
            response = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[{"role": "user", "content": prompt}],
                temperature=temp,
                max_tokens=50,
            )
            text = response.choices[0].message.content.strip()
            print(f"  {i+1}. {text}")


compare_temperatures(
    prompt="Write a one-line poem about the moon.",
    temperatures=[0.0, 0.7, 1.5],
    samples=3,
)
```

**Explanation:**
- At temperature 0.0, all 3 samples will be identical (or nearly so).
- At 0.7, you'll see moderate variety.
- At 1.5, responses will be quite different and more creative.
- This demonstrates why temperature choice matters for your use case.

</details>

---

### Problem 4 (Medium): Cost Calculator

**Task:** Write a function `estimate_cost(model, input_tokens, output_tokens)` that returns the cost in dollars. Support `gpt-4o-mini`, `gpt-4o`, and `o1`. Test it with sample values.

<details>
<summary><strong>Solution</strong></summary>

```python
# Pricing per 1M tokens (as of 2025)
PRICING = {
    "gpt-4o-mini": {"input": 0.15, "output": 0.60},
    "gpt-4o": {"input": 2.50, "output": 10.00},
    "o1": {"input": 15.00, "output": 60.00},
}


def estimate_cost(model: str, input_tokens: int, output_tokens: int) -> float:
    """
    Estimate the cost of an API call.

    Args:
        model: Model name
        input_tokens: Number of input (prompt) tokens
        output_tokens: Number of output (completion) tokens

    Returns:
        Cost in dollars
    """
    if model not in PRICING:
        raise ValueError(f"Unknown model: {model}. Known: {list(PRICING.keys())}")

    prices = PRICING[model]
    input_cost = input_tokens * (prices["input"] / 1_000_000)
    output_cost = output_tokens * (prices["output"] / 1_000_000)
    return input_cost + output_cost


# Test cases
print("=== Cost Estimates ===")
print(f"gpt-4o-mini (100 in, 200 out): ${estimate_cost('gpt-4o-mini', 100, 200):.6f}")
print(f"gpt-4o      (500 in, 1000 out): ${estimate_cost('gpt-4o', 500, 1000):.6f}")
print(f"o1          (1000 in, 2000 out): ${estimate_cost('o1', 1000, 2000):.6f}")

# Monthly estimate: 10,000 requests/day, avg 200 in + 400 out tokens
daily = 10_000
monthly_cost = daily * 30 * estimate_cost("gpt-4o-mini", 200, 400)
print(f"\nMonthly cost (10K req/day, gpt-4o-mini): ${monthly_cost:.2f}")
```

**Explanation:**
- Pricing is stored as a dict for easy lookup and updates.
- Division by 1,000,000 converts from "per million tokens" to "per token."
- The monthly estimate shows that `gpt-4o-mini` is extremely affordable.

</details>

---

### Problem 5 (Real-World): Reusable Chat Helper with Logging

**Task:** Create a `GenAIClient` class that wraps OpenAI with:
- Retry logic
- Token usage tracking across calls
- A method to print total usage and estimated cost
- Configurable model and temperature

<details>
<summary><strong>Solution</strong></summary>

```python
import os
import time
from dotenv import load_dotenv
from openai import OpenAI, RateLimitError, APIConnectionError

load_dotenv()


class GenAIClient:
    """
    Production-ready wrapper around OpenAI's API.

    Tracks token usage and costs across all calls.
    """

    PRICING = {
        "gpt-4o-mini": {"input": 0.15, "output": 0.60},
        "gpt-4o": {"input": 2.50, "output": 10.00},
    }

    def __init__(
        self,
        model: str = "gpt-4o-mini",
        temperature: float = 0.7,
        system: str = "You are a helpful assistant.",
    ):
        self.client = OpenAI()
        self.model = model
        self.temperature = temperature
        self.system = system

        # Usage tracking
        self.total_input_tokens = 0
        self.total_output_tokens = 0
        self.total_calls = 0

    def chat(self, prompt: str, max_tokens: int = 500, retries: int = 3) -> str:
        """Send a message and return the response."""
        messages = [
            {"role": "system", "content": self.system},
            {"role": "user", "content": prompt},
        ]

        for attempt in range(retries):
            try:
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    temperature=self.temperature,
                    max_tokens=max_tokens,
                )

                # Track usage
                self.total_input_tokens += response.usage.prompt_tokens
                self.total_output_tokens += response.usage.completion_tokens
                self.total_calls += 1

                return response.choices[0].message.content

            except RateLimitError:
                time.sleep(2 ** attempt)
            except APIConnectionError:
                time.sleep(1)

        raise Exception(f"Failed after {retries} retries")

    def get_usage_report(self) -> dict:
        """Return a summary of usage and costs."""
        prices = self.PRICING.get(self.model, {"input": 0, "output": 0})
        input_cost = self.total_input_tokens * (prices["input"] / 1_000_000)
        output_cost = self.total_output_tokens * (prices["output"] / 1_000_000)

        return {
            "total_calls": self.total_calls,
            "total_input_tokens": self.total_input_tokens,
            "total_output_tokens": self.total_output_tokens,
            "total_tokens": self.total_input_tokens + self.total_output_tokens,
            "estimated_cost": f"${input_cost + output_cost:.6f}",
        }

    def print_usage(self):
        """Print a formatted usage report."""
        report = self.get_usage_report()
        print("\n📊 Usage Report")
        print(f"   Model: {self.model}")
        print(f"   Calls: {report['total_calls']}")
        print(f"   Tokens: {report['total_tokens']} "
              f"({report['total_input_tokens']} in + {report['total_output_tokens']} out)")
        print(f"   Cost: {report['estimated_cost']}")


# Usage
if __name__ == "__main__":
    ai = GenAIClient(model="gpt-4o-mini", system="You are a concise Python tutor.")

    print(ai.chat("What is a decorator?"))
    print()
    print(ai.chat("What is a generator?"))
    print()
    print(ai.chat("What is a context manager?"))

    ai.print_usage()
```

**Explanation:**
- The class wraps OpenAI with retry logic and usage tracking.
- `total_input_tokens` and `total_output_tokens` accumulate across all calls.
- `get_usage_report()` returns a dict (useful for logging/monitoring).
- `print_usage()` provides a human-readable summary.
- In production, you'd persist this data to a database for billing analytics.

</details>

---

## Summary — Part 1

| Concept | Key Takeaway |
|---------|-------------|
| LLM | Predicts the next token based on context |
| Token | A chunk of text (~¾ word); you pay per token |
| `openai` library | Official Python SDK for OpenAI API |
| `python-dotenv` | Loads API keys from `.env` files |
| `chat.completions.create()` | The core method for text generation |
| Message roles | `system` (behavior), `user` (input), `assistant` (history) |
| Temperature | 0 = deterministic, 0.7 = balanced, 1.5 = creative |
| `response.usage` | Token counts for input, output, and total |
| Error handling | Use retry + exponential backoff for rate limits |

**Next:** In Part 2, you'll master **prompt engineering** — the most important skill for getting great results from LLMs.
