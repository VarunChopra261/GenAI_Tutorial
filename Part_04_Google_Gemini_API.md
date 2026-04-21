# Part 4: Google Gemini API

---

## Lesson 4.1 — Introduction to Gemini

### Learning Objectives

- Understand Gemini's model family and capabilities.
- Set up the Google Generative AI SDK.
- Make your first Gemini API call.

### Concept Explanation

**Google Gemini** is Google's most capable AI model family. It's natively multimodal — meaning it was trained on text, images, audio, and video from the start (not retrofitted).

#### Gemini Model Comparison

| Model | Strengths | Context Window | Best For |
|-------|----------|---------------|----------|
| **Gemini 2.0 Flash** | Fast, efficient | 1M tokens | Most tasks (best value) |
| **Gemini 1.5 Pro** | Most capable | 2M tokens | Complex reasoning, long documents |
| **Gemini 1.5 Flash** | Very fast | 1M tokens | High-volume, low-latency tasks |

> **Key advantage:** Gemini's context window is **massive** (up to 2M tokens). That's roughly 1,500 pages of text. You can feed entire codebases or books in a single prompt.

#### Gemini vs OpenAI

| Feature | OpenAI (GPT) | Google (Gemini) |
|---------|-------------|----------------|
| Context window | 128K tokens | Up to 2M tokens |
| Multimodal | Text + images (+ audio in GPT-4o) | Text + images + audio + video |
| Pricing | Moderate | Very competitive |
| SDK | `openai` | `google-generativeai` |
| Strengths | Largest ecosystem, function calling | Long context, multimodal, cost |

### Step-by-Step Setup

#### Step 1: Get a Gemini API Key

1. Go to https://aistudio.google.com/apikey
2. Click **"Create API key"**
3. Copy the key

#### Step 2: Add to `.env`

```env
# .env
OPENAI_API_KEY=sk-proj-your-openai-key
GOOGLE_API_KEY=your-gemini-api-key-here
```

#### Step 3: Install the SDK

```bash
pip install google-generativeai
```

#### Dependency: google-generativeai

| | |
|---|---|
| **Purpose** | Official Python SDK for Google's Gemini models |
| **Installation** | `pip install google-generativeai` |
| **Basic usage** | Configure API key, create model, `generate_content()` |
| **Docs** | https://ai.google.dev/gemini-api/docs |

### Step-by-Step Code

```python
# first_gemini.py
import os
from dotenv import load_dotenv
import google.generativeai as genai

load_dotenv()

# Configure with your API key
genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))

# Create a model instance
model = genai.GenerativeModel("gemini-2.0-flash")

# Generate content
response = model.generate_content("Explain what machine learning is in 3 sentences.")

print(response.text)
```

#### With System Instructions

```python
# gemini_system.py
import os
from dotenv import load_dotenv
import google.generativeai as genai

load_dotenv()
genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))

# System instruction is set at model creation time
model = genai.GenerativeModel(
    model_name="gemini-2.0-flash",
    system_instruction="You are a senior Python developer. Be concise and provide code examples.",
)

response = model.generate_content("What's the difference between a list and a tuple?")
print(response.text)
```

---

## Lesson 4.2 — Gemini Generation Configuration

### Learning Objectives

- Control Gemini's generation parameters.
- Compare parameter names between OpenAI and Gemini.

### Step-by-Step Code

```python
# gemini_config.py
import os
from dotenv import load_dotenv
import google.generativeai as genai

load_dotenv()
genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))

model = genai.GenerativeModel("gemini-2.0-flash")

# Configure generation parameters
config = genai.GenerationConfig(
    temperature=0.7,          # Creativity (0-2)
    top_p=0.95,               # Nucleus sampling
    top_k=40,                 # Top-K sampling (Gemini-specific)
    max_output_tokens=500,    # Max response length
    stop_sequences=["\n\n\n"], # Stop at triple newline
)

response = model.generate_content(
    "Write a haiku about programming.",
    generation_config=config,
)

print(response.text)
print(f"\nTokens used: {response.usage_metadata}")
```

#### Parameter Comparison

| OpenAI | Gemini | Description |
|--------|--------|-------------|
| `temperature` | `temperature` | Controls randomness |
| `max_tokens` | `max_output_tokens` | Max response length |
| `top_p` | `top_p` | Nucleus sampling |
| N/A | `top_k` | Consider only top K tokens |
| `stop` | `stop_sequences` | Stop generation sequences |
| `response_format` | `response_mime_type` | Output format |

---

## Lesson 4.3 — Gemini Multimodal Capabilities

### Learning Objectives

- Send images, video, and documents to Gemini.
- Use Gemini for multimodal understanding.

### Image Analysis

```python
# gemini_vision.py
import os
from dotenv import load_dotenv
import google.generativeai as genai
from pathlib import Path

load_dotenv()
genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))

model = genai.GenerativeModel("gemini-2.0-flash")


# ── Method 1: Image from file ──

def analyze_image(image_path: str, question: str = "Describe this image.") -> str:
    """Analyze a local image with Gemini."""
    image = genai.upload_file(image_path)
    response = model.generate_content([question, image])
    return response.text


# ── Method 2: Image from PIL ──

def analyze_pil_image(prompt: str):
    """
    You can also pass PIL images directly.
    pip install Pillow
    """
    from PIL import Image

    img = Image.open("photo.jpg")
    response = model.generate_content([prompt, img])
    return response.text
```

### Video Analysis (Gemini Exclusive!)

```python
# gemini_video.py
import os
import time
from dotenv import load_dotenv
import google.generativeai as genai

load_dotenv()
genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))

model = genai.GenerativeModel("gemini-2.0-flash")


def analyze_video(video_path: str, question: str) -> str:
    """
    Upload and analyze a video with Gemini.
    Supports: mp4, mpeg, mov, avi, wmv, mpg, flv, webm
    """
    print("📤 Uploading video...")
    video_file = genai.upload_file(video_path)

    # Wait for processing
    while video_file.state.name == "PROCESSING":
        print("⏳ Processing...")
        time.sleep(5)
        video_file = genai.get_file(video_file.name)

    if video_file.state.name == "FAILED":
        raise ValueError("Video processing failed")

    print("✅ Video ready! Analyzing...")
    response = model.generate_content([question, video_file])
    return response.text


# Usage (with a real video file):
# result = analyze_video("presentation.mp4", "Summarize the key points in this video.")
# print(result)
```

---

## Lesson 4.4 — Gemini Structured Output (JSON)

### Learning Objectives

- Get structured JSON output from Gemini.
- Use response MIME types.

### Step-by-Step Code

```python
# gemini_json.py
import os
import json
from dotenv import load_dotenv
import google.generativeai as genai

load_dotenv()
genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))

model = genai.GenerativeModel(
    model_name="gemini-2.0-flash",
    generation_config=genai.GenerationConfig(
        response_mime_type="application/json",  # ← Forces JSON output
        temperature=0,
    ),
)


def extract_recipe(text: str) -> dict:
    """Extract recipe info as JSON."""
    prompt = f"""Extract recipe information from this text and return JSON with:
- name: recipe name
- prep_time: preparation time
- cook_time: cooking time  
- servings: number of servings
- ingredients: list of ingredient strings
- steps: list of instruction strings

Text: {text}"""

    response = model.generate_content(prompt)
    return json.loads(response.text)


recipe_text = """
Classic Margherita Pizza (serves 4)
Prep: 20 minutes | Cook: 12 minutes

You'll need pizza dough, San Marzano tomatoes, fresh mozzarella, 
fresh basil, olive oil, and salt.

Roll out the dough to 12 inches. Spread crushed tomatoes evenly. 
Add torn mozzarella pieces. Drizzle with olive oil. 
Bake at 475°F for 10-12 minutes until crust is golden. 
Top with fresh basil leaves and serve immediately.
"""

result = extract_recipe(recipe_text)
print(json.dumps(result, indent=2))
```

---

## Lesson 4.5 — Gemini Chat Conversations

### Learning Objectives

- Build multi-turn conversations with Gemini.
- Manage conversation history.

### Step-by-Step Code

```python
# gemini_chat.py
import os
from dotenv import load_dotenv
import google.generativeai as genai

load_dotenv()
genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))

model = genai.GenerativeModel(
    model_name="gemini-2.0-flash",
    system_instruction="You are a Python tutor. Teach step by step with examples.",
)

# Start a chat session — it tracks history automatically!
chat = model.start_chat(history=[])

# Turn 1
response1 = chat.send_message("What is a Python decorator?")
print(f"Turn 1: {response1.text[:200]}...\n")

# Turn 2 — context is maintained
response2 = chat.send_message("Can you give me a practical example?")
print(f"Turn 2: {response2.text[:200]}...\n")

# Turn 3 — still remembers previous context
response3 = chat.send_message("How would I use this for logging?")
print(f"Turn 3: {response3.text[:200]}...\n")

# View conversation history
print(f"\nHistory length: {len(chat.history)} messages")
for msg in chat.history:
    print(f"  [{msg.role}]: {msg.parts[0].text[:60]}...")
```

### Streaming with Gemini

```python
# gemini_streaming.py
import os
from dotenv import load_dotenv
import google.generativeai as genai

load_dotenv()
genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))

model = genai.GenerativeModel("gemini-2.0-flash")


def stream_gemini(prompt: str):
    """Stream Gemini response chunk by chunk."""
    response = model.generate_content(prompt, stream=True)

    full_text = ""
    for chunk in response:
        print(chunk.text, end="", flush=True)
        full_text += chunk.text

    print()
    return full_text


stream_gemini("Write a short story about a time-traveling programmer. 3 paragraphs.")
```

---

## Lesson 4.6 — Building a Multi-Provider Client

### Learning Objectives

- Create a unified interface that works with both OpenAI and Gemini.
- Implement provider fallback for reliability.

### Step-by-Step Code

```python
# multi_provider.py
import os
import json
from dotenv import load_dotenv
from openai import OpenAI
import google.generativeai as genai

load_dotenv()


class MultiProviderAI:
    """
    Unified AI client that supports OpenAI and Gemini.
    Includes automatic fallback between providers.
    """

    def __init__(self):
        # Initialize OpenAI
        self.openai_client = OpenAI()

        # Initialize Gemini
        genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))
        self.gemini_model = genai.GenerativeModel("gemini-2.0-flash")

    def chat(
        self,
        prompt: str,
        provider: str = "openai",
        system: str = "You are a helpful assistant.",
        temperature: float = 0.7,
        max_tokens: int = 500,
        fallback: bool = True,
    ) -> dict:
        """
        Send a prompt to the specified provider.
        Falls back to the other provider on failure.
        """
        providers = [provider]
        if fallback:
            other = "gemini" if provider == "openai" else "openai"
            providers.append(other)

        for p in providers:
            try:
                if p == "openai":
                    return self._call_openai(prompt, system, temperature, max_tokens)
                else:
                    return self._call_gemini(prompt, system, temperature, max_tokens)
            except Exception as e:
                print(f"⚠️ {p} failed: {e}")
                if p == providers[-1]:
                    raise

        raise RuntimeError("All providers failed")

    def _call_openai(self, prompt, system, temperature, max_tokens) -> dict:
        response = self.openai_client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
            temperature=temperature,
            max_tokens=max_tokens,
        )
        return {
            "provider": "openai",
            "model": response.model,
            "text": response.choices[0].message.content,
            "tokens": response.usage.total_tokens,
        }

    def _call_gemini(self, prompt, system, temperature, max_tokens) -> dict:
        model = genai.GenerativeModel(
            model_name="gemini-2.0-flash",
            system_instruction=system,
            generation_config=genai.GenerationConfig(
                temperature=temperature,
                max_output_tokens=max_tokens,
            ),
        )
        response = model.generate_content(prompt)
        return {
            "provider": "gemini",
            "model": "gemini-2.0-flash",
            "text": response.text,
            "tokens": None,  # Token count varies by API version
        }


# Usage
ai = MultiProviderAI()

# Use OpenAI
result = ai.chat("What is recursion?", provider="openai")
print(f"[{result['provider']}] {result['text'][:100]}...")

# Use Gemini
result = ai.chat("What is recursion?", provider="gemini")
print(f"[{result['provider']}] {result['text'][:100]}...")

# With automatic fallback (if OpenAI fails, try Gemini)
result = ai.chat("What is recursion?", provider="openai", fallback=True)
print(f"[{result['provider']}] {result['text'][:100]}...")
```

---

## Practice Problems — Part 4

### Problem 1 (Easy): Gemini Hello World

**Task:** Set up the Gemini SDK, make a basic text generation call, and print the response along with token usage metadata.

<details>
<summary><strong>Solution</strong></summary>

```python
import os
from dotenv import load_dotenv
import google.generativeai as genai

load_dotenv()
genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))

model = genai.GenerativeModel("gemini-2.0-flash")

response = model.generate_content(
    "What are the top 3 programming languages to learn in 2025?",
    generation_config=genai.GenerationConfig(
        temperature=0.5,
        max_output_tokens=200,
    ),
)

print(response.text)
print(f"\nUsage: {response.usage_metadata}")
```

</details>

---

### Problem 2 (Easy): Gemini Chat Session

**Task:** Create a chat session that has a 5-turn conversation about learning Python. Print each turn and the final history length.

<details>
<summary><strong>Solution</strong></summary>

```python
import os
from dotenv import load_dotenv
import google.generativeai as genai

load_dotenv()
genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))

model = genai.GenerativeModel(
    "gemini-2.0-flash",
    system_instruction="You are a Python tutor. Keep responses under 100 words.",
)

chat = model.start_chat()

questions = [
    "I'm new to Python. Where should I start?",
    "What's a variable?",
    "How do I create a list?",
    "What's a for loop?",
    "Can you give me a small exercise?",
]

for i, q in enumerate(questions, 1):
    response = chat.send_message(q)
    print(f"\n--- Turn {i} ---")
    print(f"You: {q}")
    print(f"AI: {response.text}")

print(f"\nTotal messages in history: {len(chat.history)}")
```

</details>

---

### Problem 3 (Medium): Gemini JSON Data Extractor

**Task:** Use Gemini's `response_mime_type="application/json"` to extract structured event data (name, date, location, description) from free-text event announcements.

<details>
<summary><strong>Solution</strong></summary>

```python
import os
import json
from dotenv import load_dotenv
import google.generativeai as genai

load_dotenv()
genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))

model = genai.GenerativeModel(
    "gemini-2.0-flash",
    generation_config=genai.GenerationConfig(
        response_mime_type="application/json",
        temperature=0,
    ),
)


def extract_event(text: str) -> dict:
    prompt = f"""Extract event information from this text. Return JSON with:
- name: event name
- date: event date (ISO format if possible)
- location: venue/location
- description: brief description
- is_free: boolean whether the event is free

Text: {text}"""

    response = model.generate_content(prompt)
    return json.loads(response.text)


events = [
    "Join us for PyCon 2025 at the Salt Lake City Convention Center on May 14-22! "
    "Early bird tickets start at $350.",

    "Free community meetup: AI & Coffee at Blue Bottle Coffee, SF. "
    "Saturday, March 8th at 10am. Come chat about the latest in GenAI!",
]

for event_text in events:
    result = extract_event(event_text)
    print(json.dumps(result, indent=2))
    print()
```

</details>

---

### Problem 4 (Medium): Provider Comparison Tool

**Task:** Build a function that sends the same prompt to both OpenAI and Gemini, then compares: response length, response time, and similarity.

<details>
<summary><strong>Solution</strong></summary>

```python
import os
import time
from dotenv import load_dotenv
from openai import OpenAI
import google.generativeai as genai

load_dotenv()

openai_client = OpenAI()
genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))
gemini_model = genai.GenerativeModel("gemini-2.0-flash")


def compare_providers(prompt: str) -> dict:
    """Compare OpenAI and Gemini on the same prompt."""

    # OpenAI
    start = time.time()
    oai_resp = openai_client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
        max_tokens=300,
        temperature=0.5,
    )
    oai_time = time.time() - start
    oai_text = oai_resp.choices[0].message.content

    # Gemini
    start = time.time()
    gem_resp = gemini_model.generate_content(
        prompt,
        generation_config=genai.GenerationConfig(max_output_tokens=300, temperature=0.5),
    )
    gem_time = time.time() - start
    gem_text = gem_resp.text

    return {
        "prompt": prompt[:60] + "...",
        "openai": {
            "response": oai_text[:150] + "...",
            "length": len(oai_text),
            "time": f"{oai_time:.2f}s",
            "tokens": oai_resp.usage.total_tokens,
        },
        "gemini": {
            "response": gem_text[:150] + "...",
            "length": len(gem_text),
            "time": f"{gem_time:.2f}s",
        },
    }


import json
result = compare_providers("Explain the concept of recursion in programming.")
print(json.dumps(result, indent=2))
```

</details>

---

### Problem 5 (Real-World): Multi-Provider Chat Application

**Task:** Build an interactive terminal chat that lets the user switch between OpenAI and Gemini mid-conversation using `/switch` command. Maintain conversation history for both.

<details>
<summary><strong>Solution</strong></summary>

```python
import os
import json
from dotenv import load_dotenv
from openai import OpenAI
import google.generativeai as genai

load_dotenv()

openai_client = OpenAI()
genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))


class DualProviderChat:
    """Chat app that can switch between OpenAI and Gemini."""

    def __init__(self):
        self.provider = "openai"  # Default

        # OpenAI conversation history
        self.openai_messages = [
            {"role": "system", "content": "You are a helpful assistant."},
        ]

        # Gemini chat session
        gemini_model = genai.GenerativeModel(
            "gemini-2.0-flash",
            system_instruction="You are a helpful assistant.",
        )
        self.gemini_chat = gemini_model.start_chat()

    def send(self, message: str) -> str:
        if self.provider == "openai":
            return self._send_openai(message)
        else:
            return self._send_gemini(message)

    def _send_openai(self, message: str) -> str:
        self.openai_messages.append({"role": "user", "content": message})
        response = openai_client.chat.completions.create(
            model="gpt-4o-mini",
            messages=self.openai_messages,
            max_tokens=300,
        )
        reply = response.choices[0].message.content
        self.openai_messages.append({"role": "assistant", "content": reply})
        return reply

    def _send_gemini(self, message: str) -> str:
        response = self.gemini_chat.send_message(message)
        return response.text

    def switch_provider(self):
        self.provider = "gemini" if self.provider == "openai" else "openai"
        return self.provider


def run_dual_chat():
    chat = DualProviderChat()
    print(f"🤖 Chat started with [{chat.provider}]")
    print("Commands: /switch (change provider), /quit (exit)\n")

    while True:
        user_input = input("You: ").strip()

        if user_input.lower() in ("/quit", "quit", "exit"):
            print("Goodbye!")
            break

        if user_input.lower() == "/switch":
            new = chat.switch_provider()
            print(f"🔄 Switched to [{new}]\n")
            continue

        if not user_input:
            continue

        reply = chat.send(user_input)
        print(f"AI [{chat.provider}]: {reply}\n")


if __name__ == "__main__":
    run_dual_chat()
```

**Explanation:**
- Each provider keeps its own conversation history.
- `/switch` toggles between OpenAI and Gemini seamlessly.
- Gemini's `start_chat()` auto-manages history, while OpenAI requires manual list management.
- In production, you'd sync histories or use a shared context format.

</details>

---

## Summary — Part 4

| Concept | Key Takeaway |
|---------|-------------|
| **Gemini models** | 2.0 Flash (fast + cheap), 1.5 Pro (most capable, 2M context) |
| **SDK setup** | `google-generativeai` + `genai.configure(api_key=...)` |
| **System instructions** | Set at model creation: `GenerativeModel(system_instruction="...")` |
| **Generation config** | Similar to OpenAI: temperature, top_p, `max_output_tokens` |
| **Multimodal** | Native support for images, video, audio, documents |
| **JSON mode** | `response_mime_type="application/json"` forces structured output |
| **Chat sessions** | `model.start_chat()` auto-manages conversation history |
| **Streaming** | `stream=True` works just like OpenAI |
| **Multi-provider** | Build unified interfaces for reliability and cost optimization |

**Next:** In Part 5, you'll learn about **Embeddings and Vector Databases** — the foundation for search, similarity, and RAG systems.
