# Part 3: OpenAI API Deep Dive

---

## Lesson 3.1 — Streaming Responses

### Learning Objectives

- Stream LLM responses token-by-token.
- Understand why streaming improves user experience.
- Handle streamed responses in code.

### Concept Explanation

Without streaming, the user waits for the entire response before seeing anything. With streaming, text appears word-by-word — just like ChatGPT.

```
Without streaming:
  [User sends prompt] → [waits 5 seconds] → [entire response appears]

With streaming:
  [User sends prompt] → [tokens appear one by one in real time]
```

### Step-by-Step Code

```python
# streaming.py
import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI()


def stream_response(prompt: str, system: str = "You are a helpful assistant."):
    """Stream a response token by token."""
    stream = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
        ],
        temperature=0.7,
        max_tokens=500,
        stream=True,  # ← This enables streaming
    )

    full_response = ""
    for chunk in stream:
        # Each chunk contains a small piece of the response
        delta = chunk.choices[0].delta

        if delta.content:
            print(delta.content, end="", flush=True)  # Print without newline
            full_response += delta.content

    print()  # Final newline
    return full_response


# Usage
print("=== Streaming Demo ===")
response = stream_response("Write a short story about a robot learning to cook. 3 paragraphs.")
print(f"\n[Total length: {len(response)} characters]")
```

#### Streaming with Token Counting

```python
# streaming_with_usage.py
import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI()


def stream_with_usage(prompt: str) -> dict:
    """Stream response and track token usage."""
    stream = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
        stream=True,
        stream_options={"include_usage": True},  # ← Include usage stats
    )

    full_response = ""
    usage = None

    for chunk in stream:
        if chunk.choices and chunk.choices[0].delta.content:
            content = chunk.choices[0].delta.content
            print(content, end="", flush=True)
            full_response += content

        # Usage comes in the final chunk
        if chunk.usage:
            usage = chunk.usage

    print()
    return {
        "response": full_response,
        "input_tokens": usage.prompt_tokens if usage else 0,
        "output_tokens": usage.completion_tokens if usage else 0,
    }


result = stream_with_usage("List 5 benefits of exercise.")
print(f"\nTokens: {result['input_tokens']} in, {result['output_tokens']} out")
```

---

## Lesson 3.2 — Function Calling (Tool Use)

### Learning Objectives

- Understand what function calling is.
- Define tools/functions for the model.
- Process function call responses.

### Concept Explanation

**Function calling** lets the model request that your code executes a specific function with specific arguments. The model doesn't execute the function — it tells you which function to call and what arguments to use.

```
┌──────────┐    "What's the weather?"     ┌──────────┐
│          │ ────────────────────────────→ │          │
│   Your   │                               │   LLM    │
│   Code   │ ←──────────────────────────── │  (GPT)   │
│          │  "Call get_weather(city=NYC)"  │          │
│          │                               └──────────┘
│          │
│          │ → [Your code calls get_weather("NYC")]
│          │ → [Result: "72°F, Sunny"]
│          │
│          │  "The weather result is: 72°F" ┌──────────┐
│          │ ────────────────────────────→  │          │
│          │                                │   LLM    │
│          │ ←──────────────────────────── │          │
│          │  "It's 72°F and sunny in NYC" │          │
└──────────┘                               └──────────┘
```

### Step-by-Step Code

```python
# function_calling.py
import os
import json
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI()


# ── Step 1: Define your actual Python functions ──

def get_weather(city: str, unit: str = "fahrenheit") -> dict:
    """Simulate a weather API call."""
    # In production, you'd call a real weather API
    weather_data = {
        "New York": {"temp": 72, "condition": "Sunny"},
        "London": {"temp": 15, "condition": "Cloudy"},
        "Tokyo": {"temp": 28, "condition": "Humid"},
    }
    data = weather_data.get(city, {"temp": 20, "condition": "Unknown"})
    return {"city": city, "temperature": data["temp"], "unit": unit, "condition": data["condition"]}


def calculate_tip(bill_amount: float, tip_percentage: float) -> dict:
    """Calculate tip amount."""
    tip = bill_amount * (tip_percentage / 100)
    return {"bill": bill_amount, "tip_percentage": tip_percentage, "tip": tip, "total": bill_amount + tip}


# ── Step 2: Define the tools for the model ──

tools = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get the current weather for a city",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {
                        "type": "string",
                        "description": "The city name, e.g., 'New York'",
                    },
                    "unit": {
                        "type": "string",
                        "enum": ["fahrenheit", "celsius"],
                        "description": "Temperature unit",
                    },
                },
                "required": ["city"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculate_tip",
            "description": "Calculate the tip for a restaurant bill",
            "parameters": {
                "type": "object",
                "properties": {
                    "bill_amount": {
                        "type": "number",
                        "description": "The bill amount in dollars",
                    },
                    "tip_percentage": {
                        "type": "number",
                        "description": "Tip percentage (e.g., 15, 20)",
                    },
                },
                "required": ["bill_amount", "tip_percentage"],
            },
        },
    },
]

# Map function names to actual functions
available_functions = {
    "get_weather": get_weather,
    "calculate_tip": calculate_tip,
}


# ── Step 3: Send a message and handle function calls ──

def chat_with_tools(user_message: str) -> str:
    """Send a message and handle any function calls the model requests."""
    messages = [
        {"role": "system", "content": "You are a helpful assistant with access to tools."},
        {"role": "user", "content": user_message},
    ]

    # First API call — model decides if it needs to call a tool
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=messages,
        tools=tools,
        tool_choice="auto",  # Let the model decide
    )

    response_message = response.choices[0].message

    # Check if the model wants to call a function
    if response_message.tool_calls:
        messages.append(response_message)  # Add assistant's response

        # Process each tool call
        for tool_call in response_message.tool_calls:
            function_name = tool_call.function.name
            function_args = json.loads(tool_call.function.arguments)

            print(f"🔧 Calling: {function_name}({function_args})")

            # Execute the function
            function = available_functions[function_name]
            result = function(**function_args)

            # Send the result back to the model
            messages.append({
                "role": "tool",
                "tool_call_id": tool_call.id,
                "content": json.dumps(result),
            })

        # Second API call — model generates final response using tool results
        final_response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=messages,
        )
        return final_response.choices[0].message.content
    else:
        # No function call needed — return direct response
        return response_message.content


# Test
print(chat_with_tools("What's the weather in Tokyo?"))
print()
print(chat_with_tools("My dinner bill is $85. What's a 20% tip?"))
print()
print(chat_with_tools("Hello, how are you?"))  # No tool needed
```

#### Function Calling Flow

| Step | What Happens |
|------|-------------|
| 1. User sends message | "What's the weather in NYC?" |
| 2. Model returns `tool_calls` | `get_weather(city="New York")` |
| 3. Your code executes the function | Returns `{"temp": 72, ...}` |
| 4. You send the result back | As a `"role": "tool"` message |
| 5. Model generates final answer | "It's 72°F and sunny in New York!" |

---

## Lesson 3.3 — Vision (Image Understanding)

### Learning Objectives

- Send images to the model for analysis.
- Understand base64 encoding and URL-based image input.
- Build practical image analysis tools.

### Step-by-Step Code

```python
# vision.py
import os
import base64
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI()


# ── Method 1: Image from URL ──

def analyze_image_url(image_url: str, question: str = "Describe this image.") -> str:
    """Analyze an image from a URL."""
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": question},
                    {
                        "type": "image_url",
                        "image_url": {"url": image_url},
                    },
                ],
            },
        ],
        max_tokens=300,
    )
    return response.choices[0].message.content


# ── Method 2: Image from local file (base64) ──

def analyze_local_image(image_path: str, question: str = "Describe this image.") -> str:
    """Analyze a local image file."""
    # Read and encode the image
    with open(image_path, "rb") as f:
        base64_image = base64.b64encode(f.read()).decode("utf-8")

    # Detect image type from extension
    ext = image_path.rsplit(".", 1)[-1].lower()
    media_type = {"jpg": "jpeg", "jpeg": "jpeg", "png": "png", "gif": "gif", "webp": "webp"}.get(ext, "jpeg")

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": question},
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/{media_type};base64,{base64_image}",
                        },
                    },
                ],
            },
        ],
        max_tokens=500,
    )
    return response.choices[0].message.content


# Usage
result = analyze_image_url(
    "https://upload.wikimedia.org/wikipedia/commons/thumb/4/47/PNG_transparency_demonstration_1.png/300px-PNG_transparency_demonstration_1.png",
    "What do you see in this image? Be specific.",
)
print(result)
```

#### Vision Use Cases

| Use Case | Prompt Example |
|----------|---------------|
| **Image description** | "Describe this image in detail." |
| **OCR/Text extraction** | "Extract all text from this image." |
| **Code from screenshot** | "Convert this UI screenshot to HTML/CSS." |
| **Chart analysis** | "What are the key trends in this chart?" |
| **Object counting** | "How many people are in this image?" |
| **Comparison** | Send 2 images: "Compare these two designs." |

---

## Lesson 3.4 — Audio: Speech-to-Text and Text-to-Speech

### Learning Objectives

- Transcribe audio to text using Whisper.
- Generate speech from text.

### Step-by-Step Code

#### Speech-to-Text (Whisper)

```python
# speech_to_text.py
import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI()


def transcribe_audio(file_path: str, language: str = None) -> str:
    """
    Transcribe an audio file to text using Whisper.

    Supported formats: mp3, mp4, mpeg, mpga, m4a, wav, webm
    Max file size: 25 MB
    """
    with open(file_path, "rb") as audio_file:
        params = {
            "model": "whisper-1",
            "file": audio_file,
        }
        if language:
            params["language"] = language  # ISO 639-1 code (e.g., "en", "fr")

        transcript = client.audio.transcriptions.create(**params)

    return transcript.text


# Usage (you'd need an actual audio file)
# text = transcribe_audio("meeting_recording.mp3")
# print(text)
```

#### Text-to-Speech

```python
# text_to_speech.py
import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI()


def text_to_speech(text: str, output_path: str = "output.mp3", voice: str = "alloy"):
    """
    Convert text to speech.

    Voices: alloy, echo, fable, onyx, nova, shimmer
    """
    response = client.audio.speech.create(
        model="tts-1",
        voice=voice,
        input=text,
    )

    response.stream_to_file(output_path)
    print(f"✅ Audio saved to {output_path}")


# Usage
text_to_speech("Hello! Welcome to the GenAI tutorial. Let's learn together.", voice="nova")
```

| Voice | Description |
|-------|-------------|
| `alloy` | Neutral, balanced |
| `echo` | Warm, conversational |
| `fable` | British, storytelling |
| `onyx` | Deep, authoritative |
| `nova` | Friendly, energetic |
| `shimmer` | Soft, calm |

---

## Lesson 3.5 — Token Counting with tiktoken

### Learning Objectives

- Count tokens before making API calls.
- Estimate costs before sending prompts.
- Truncate text to fit context windows.

#### Dependency: tiktoken

| | |
|---|---|
| **Purpose** | Count tokens for OpenAI models offline (no API call needed) |
| **Installation** | `pip install tiktoken` |
| **Basic usage** | Encode text to tokens, count them, decode back |

```bash
pip install tiktoken
```

### Step-by-Step Code

```python
# token_counting.py
import tiktoken


def count_tokens(text: str, model: str = "gpt-4o-mini") -> int:
    """Count the number of tokens in a text string."""
    encoding = tiktoken.encoding_for_model(model)
    tokens = encoding.encode(text)
    return len(tokens)


def truncate_to_token_limit(text: str, max_tokens: int, model: str = "gpt-4o-mini") -> str:
    """Truncate text to fit within a token limit."""
    encoding = tiktoken.encoding_for_model(model)
    tokens = encoding.encode(text)

    if len(tokens) <= max_tokens:
        return text

    # Truncate and decode back to text
    truncated_tokens = tokens[:max_tokens]
    return encoding.decode(truncated_tokens)


def estimate_chat_tokens(messages: list[dict], model: str = "gpt-4o-mini") -> int:
    """
    Estimate total tokens for a chat completion request.

    Each message has overhead tokens for role formatting.
    """
    encoding = tiktoken.encoding_for_model(model)
    total = 0

    for message in messages:
        total += 4  # Every message has ~4 tokens of overhead
        for key, value in message.items():
            total += len(encoding.encode(value))

    total += 2  # Every reply starts with <|start|>assistant<|message|>
    return total


# ── Usage ──

print("=== Token Counting ===")
texts = [
    "Hello, world!",
    "Explain quantum computing in simple terms.",
    "A" * 1000,  # 1000 'A' characters
]

for text in texts:
    tokens = count_tokens(text)
    print(f"  '{text[:50]}...' → {tokens} tokens")

print("\n=== Chat Token Estimation ===")
messages = [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": "What is machine learning?"},
]
estimated = estimate_chat_tokens(messages)
print(f"  Estimated input tokens: {estimated}")

print("\n=== Truncation ===")
long_text = "This is a very long text. " * 100
truncated = truncate_to_token_limit(long_text, max_tokens=20)
print(f"  Original: {count_tokens(long_text)} tokens")
print(f"  Truncated: {count_tokens(truncated)} tokens")
print(f"  Text: '{truncated}'")
```

---

## Practice Problems — Part 3

### Problem 1 (Easy): Streaming Chat

**Task:** Build a function that streams a response and returns both the full text and the total time taken.

<details>
<summary><strong>Solution</strong></summary>

```python
import os
import time
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI()


def timed_stream(prompt: str) -> dict:
    start = time.time()

    stream = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
        stream=True,
        max_tokens=200,
    )

    full_text = ""
    first_token_time = None

    for chunk in stream:
        if chunk.choices and chunk.choices[0].delta.content:
            content = chunk.choices[0].delta.content
            if first_token_time is None:
                first_token_time = time.time() - start
            print(content, end="", flush=True)
            full_text += content

    total_time = time.time() - start
    print()

    return {
        "response": full_text,
        "time_to_first_token": f"{first_token_time:.2f}s",
        "total_time": f"{total_time:.2f}s",
    }


result = timed_stream("List 5 programming languages and their primary use cases.")
print(f"\nTime to first token: {result['time_to_first_token']}")
print(f"Total time: {result['total_time']}")
```

**Explanation:**
- `first_token_time` measures how quickly the model starts responding (latency).
- `total_time` measures the full generation duration.
- Streaming typically has ~200-500ms time-to-first-token, while non-streaming has multi-second waits.

</details>

---

### Problem 2 (Easy): Image Describer

**Task:** Write a function that takes an image URL and returns a structured description: `subject`, `colors`, `mood`, `setting` as JSON.

<details>
<summary><strong>Solution</strong></summary>

```python
import os
import json
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI()


def describe_image(image_url: str) -> dict:
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": (
                            "Describe this image. Return JSON with:\n"
                            "- subject: what the image is about\n"
                            "- colors: dominant colors (list)\n"
                            "- mood: emotional tone\n"
                            "- setting: where/when this takes place"
                        ),
                    },
                    {"type": "image_url", "image_url": {"url": image_url}},
                ],
            },
        ],
        response_format={"type": "json_object"},
        max_tokens=200,
    )
    return json.loads(response.choices[0].message.content)


# Test with a public image
result = describe_image(
    "https://upload.wikimedia.org/wikipedia/commons/thumb/b/b6/Image_created_with_a_mobile_phone.png/1200px-Image_created_with_a_mobile_phone.png"
)
print(json.dumps(result, indent=2))
```

</details>

---

### Problem 3 (Medium): Multi-Tool Agent

**Task:** Create a function-calling setup with 3 tools: `search_web(query)`, `get_time(timezone)`, and `do_math(expression)`. Handle the complete request-response flow.

<details>
<summary><strong>Solution</strong></summary>

```python
import os
import json
from datetime import datetime
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI()


# Tool implementations
def search_web(query: str) -> str:
    """Simulate a web search."""
    return f"Top results for '{query}': [Result 1: Wikipedia article] [Result 2: Tutorial]"


def get_time(timezone: str) -> str:
    """Return current time (simplified)."""
    return f"Current time in {timezone}: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} (server time)"


def do_math(expression: str) -> str:
    """Evaluate a math expression safely."""
    try:
        # Only allow safe math operations
        allowed = set("0123456789+-*/.() ")
        if all(c in allowed for c in expression):
            result = eval(expression)
            return f"{expression} = {result}"
        return "Error: Invalid expression"
    except Exception as e:
        return f"Error: {str(e)}"


tools = [
    {
        "type": "function",
        "function": {
            "name": "search_web",
            "description": "Search the web for information",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string", "description": "Search query"}},
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_time",
            "description": "Get the current time in a timezone",
            "parameters": {
                "type": "object",
                "properties": {"timezone": {"type": "string", "description": "Timezone (e.g., EST, PST, UTC)"}},
                "required": ["timezone"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "do_math",
            "description": "Calculate a math expression",
            "parameters": {
                "type": "object",
                "properties": {"expression": {"type": "string", "description": "Math expression (e.g., '2 + 2')"}},
                "required": ["expression"],
            },
        },
    },
]

TOOL_MAP = {"search_web": search_web, "get_time": get_time, "do_math": do_math}


def agent_chat(user_message: str) -> str:
    messages = [
        {"role": "system", "content": "You have tools available. Use them when needed."},
        {"role": "user", "content": user_message},
    ]

    response = client.chat.completions.create(
        model="gpt-4o-mini", messages=messages, tools=tools, tool_choice="auto"
    )

    msg = response.choices[0].message

    if msg.tool_calls:
        messages.append(msg)
        for tc in msg.tool_calls:
            fn = TOOL_MAP[tc.function.name]
            args = json.loads(tc.function.arguments)
            result = fn(**args)
            print(f"  🔧 {tc.function.name}({args}) → {result}")
            messages.append({"role": "tool", "tool_call_id": tc.id, "content": str(result)})

        final = client.chat.completions.create(model="gpt-4o-mini", messages=messages)
        return final.choices[0].message.content

    return msg.content


print(agent_chat("What is 15% of 280?"))
print()
print(agent_chat("Search for the latest Python release"))
print()
print(agent_chat("What time is it in EST?"))
```

</details>

---

### Problem 4 (Medium): Token Budget Manager

**Task:** Create a `TokenBudget` class that tracks usage across multiple calls and stops making calls when a budget is exceeded. It should support setting daily token limits.

<details>
<summary><strong>Solution</strong></summary>

```python
import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()


class TokenBudget:
    """Manage token usage with a daily budget."""

    def __init__(self, daily_limit: int = 50_000, model: str = "gpt-4o-mini"):
        self.client = OpenAI()
        self.model = model
        self.daily_limit = daily_limit
        self.tokens_used = 0
        self.calls_made = 0

    @property
    def tokens_remaining(self) -> int:
        return max(0, self.daily_limit - self.tokens_used)

    @property
    def budget_exceeded(self) -> bool:
        return self.tokens_used >= self.daily_limit

    def chat(self, prompt: str, max_tokens: int = 200) -> str:
        if self.budget_exceeded:
            raise RuntimeError(
                f"Token budget exceeded! Used {self.tokens_used}/{self.daily_limit}. "
                "Reset or increase limit."
            )

        # Cap max_tokens to remaining budget
        safe_max = min(max_tokens, self.tokens_remaining)

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=safe_max,
        )

        self.tokens_used += response.usage.total_tokens
        self.calls_made += 1

        return response.choices[0].message.content

    def report(self):
        pct = (self.tokens_used / self.daily_limit) * 100
        print(f"📊 Budget: {self.tokens_used:,}/{self.daily_limit:,} tokens ({pct:.1f}%)")
        print(f"   Remaining: {self.tokens_remaining:,} tokens")
        print(f"   Calls made: {self.calls_made}")

    def reset(self):
        self.tokens_used = 0
        self.calls_made = 0


# Usage
budget = TokenBudget(daily_limit=5_000)

for i in range(3):
    try:
        answer = budget.chat(f"What is fact #{i+1} about space?", max_tokens=100)
        print(f"Q{i+1}: {answer[:80]}...")
    except RuntimeError as e:
        print(f"⛔ {e}")
        break

budget.report()
```

</details>

---

### Problem 5 (Real-World): Conversational Chat with Memory and Tools

**Task:** Build a full conversation loop that: maintains message history, supports function calling (calculator + web search), handles streaming, and lets the user type "quit" to exit.

<details>
<summary><strong>Solution</strong></summary>

```python
import os
import json
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI()


def calculator(expression: str) -> str:
    try:
        allowed = set("0123456789+-*/.() ")
        if all(c in allowed for c in expression):
            return str(eval(expression))
        return "Invalid expression"
    except Exception as e:
        return f"Error: {e}"


tools = [
    {
        "type": "function",
        "function": {
            "name": "calculator",
            "description": "Evaluate a mathematical expression",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {"type": "string", "description": "Math expression"}
                },
                "required": ["expression"],
            },
        },
    },
]

TOOL_MAP = {"calculator": calculator}


def run_chat():
    """Interactive chat loop with memory and tool use."""
    messages = [
        {"role": "system", "content": "You are a helpful assistant. Use the calculator tool for math."},
    ]

    print("🤖 Chat started! Type 'quit' to exit.\n")

    while True:
        user_input = input("You: ").strip()
        if user_input.lower() in ("quit", "exit", "q"):
            print("Goodbye!")
            break

        if not user_input:
            continue

        messages.append({"role": "user", "content": user_input})

        # Stream the response
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=messages,
            tools=tools,
            tool_choice="auto",
            stream=False,  # Non-streaming for tool support simplicity
        )

        msg = response.choices[0].message

        # Handle tool calls
        if msg.tool_calls:
            messages.append(msg)
            for tc in msg.tool_calls:
                fn = TOOL_MAP[tc.function.name]
                args = json.loads(tc.function.arguments)
                result = fn(**args)
                print(f"  🔧 {tc.function.name}: {args} → {result}")
                messages.append({"role": "tool", "tool_call_id": tc.id, "content": result})

            # Get final response after tool use
            final = client.chat.completions.create(
                model="gpt-4o-mini", messages=messages
            )
            assistant_reply = final.choices[0].message.content
        else:
            assistant_reply = msg.content

        messages.append({"role": "assistant", "content": assistant_reply})
        print(f"AI: {assistant_reply}\n")


if __name__ == "__main__":
    run_chat()
```

**Explanation:**
- `messages` list grows with each turn — this is the conversation memory.
- Tool calls are handled inline, then a follow-up API call generates the final response.
- The conversation persists until the user types "quit."
- In production, you'd persist `messages` to a database.

</details>

---

## Summary — Part 3

| Concept | Key Takeaway |
|---------|-------------|
| **Streaming** | `stream=True` delivers tokens in real-time; huge UX improvement |
| **Function calling** | Model requests tool execution; you run the code and return results |
| **Vision** | Send images via URL or base64; model can describe, OCR, analyze |
| **Whisper** | Transcribe audio to text |
| **TTS** | Convert text to natural-sounding speech |
| **tiktoken** | Count tokens offline to estimate costs and manage context limits |
| **Tool definitions** | JSON schema describing function name, description, parameters |
| `tool_choice="auto"` | Model decides whether to use a tool or respond directly |

**Next:** In Part 4, you'll learn the **Google Gemini API** — Google's multimodal model with massive context windows.
