# Part 2: Prompt Engineering

---

## Lesson 2.1 — Why Prompt Engineering Matters

### Learning Objectives

- Understand why prompt engineering is the #1 skill for GenAI engineers.
- Know the difference between good and bad prompts.
- Learn the anatomy of an effective prompt.

### Concept Explanation

**Prompt engineering** is the art and science of crafting inputs that get the best possible outputs from LLMs. The same model can give terrible or excellent results depending entirely on how you ask.

#### Bad vs Good Prompts

| Bad Prompt | Good Prompt |
|-----------|------------|
| "Fix my code" | "Fix the bug in this Python function. The function should return the sum of even numbers in a list, but it's returning the sum of all numbers. Here's the code: ..." |
| "Write about databases" | "Write a 200-word explanation of SQL vs NoSQL databases for a backend developer who has used MySQL but never MongoDB. Focus on practical differences." |
| "Translate this" | "Translate the following English text to French. Maintain a formal tone. Text: ..." |

**Key insight:** The more context, constraints, and specificity you provide, the better the output.

#### The Prompt Anatomy

```
┌────────────────────────────────────────────┐
│  SYSTEM PROMPT (who the model is)          │
│  "You are a senior Python developer..."    │
├────────────────────────────────────────────┤
│  CONTEXT (background information)          │
│  "We're building a REST API for..."        │
├────────────────────────────────────────────┤
│  INSTRUCTION (what to do)                  │
│  "Write a function that..."                │
├────────────────────────────────────────────┤
│  INPUT DATA (what to work with)            │
│  "Here's the data: ..."                    │
├────────────────────────────────────────────┤
│  OUTPUT FORMAT (how to respond)            │
│  "Respond in JSON with keys: ..."          │
├────────────────────────────────────────────┤
│  CONSTRAINTS (rules and limits)            │
│  "Keep it under 100 words. No jargon."     │
└────────────────────────────────────────────┘
```

---

## Lesson 2.2 — Prompting Techniques

### Learning Objectives

- Master zero-shot, few-shot, and chain-of-thought prompting.
- Know when to use each technique.
- Implement them in code.

### Zero-Shot Prompting

Ask the model to do something with **no examples** — just instructions.

```python
# zero_shot.py
import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI()


def zero_shot_classify(text: str) -> str:
    """Classify text sentiment with zero examples."""
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {
                "role": "system",
                "content": "You are a sentiment classifier. "
                           "Classify the given text as POSITIVE, NEGATIVE, or NEUTRAL. "
                           "Respond with only the label.",
            },
            {"role": "user", "content": text},
        ],
        temperature=0,
        max_tokens=10,
    )
    return response.choices[0].message.content.strip()


# Test
print(zero_shot_classify("This product is absolutely amazing!"))   # POSITIVE
print(zero_shot_classify("The delivery was late and the box was damaged."))  # NEGATIVE
print(zero_shot_classify("The package arrived on Tuesday."))  # NEUTRAL
```

**When to use:** Simple tasks where the model already knows how to do it.

### Few-Shot Prompting

Provide **examples** in the prompt so the model learns the pattern.

```python
# few_shot.py
import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI()


def few_shot_extract_data(text: str) -> str:
    """Extract structured data from text using few-shot examples."""
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {
                "role": "system",
                "content": "Extract the person's name, age, and city from the text. "
                           "Respond in the format: Name: ..., Age: ..., City: ...",
            },
            # Example 1
            {
                "role": "user",
                "content": "My name is Sarah and I'm 28 years old, living in Boston.",
            },
            {
                "role": "assistant",
                "content": "Name: Sarah, Age: 28, City: Boston",
            },
            # Example 2
            {
                "role": "user",
                "content": "Hi, I'm Carlos, a 35-year-old from Madrid.",
            },
            {
                "role": "assistant",
                "content": "Name: Carlos, Age: 35, City: Madrid",
            },
            # Actual request
            {
                "role": "user",
                "content": text,
            },
        ],
        temperature=0,
        max_tokens=50,
    )
    return response.choices[0].message.content.strip()


# Test
result = few_shot_extract_data(
    "I'm Priya, 42, and I've been living in Tokyo for three years."
)
print(result)  # Name: Priya, Age: 42, City: Tokyo
```

**When to use:** When you need the model to follow a specific format or handle tasks it might not do well with zero instructions.

### Chain-of-Thought (CoT) Prompting

Ask the model to **think step by step** before giving the final answer.

```python
# chain_of_thought.py
import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI()


def solve_with_cot(problem: str) -> str:
    """Use chain-of-thought prompting for reasoning tasks."""
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a math tutor. When solving problems:\n"
                    "1. Break the problem into steps\n"
                    "2. Show your reasoning for each step\n"
                    "3. Give the final answer on the last line as: ANSWER: ..."
                ),
            },
            {"role": "user", "content": problem},
        ],
        temperature=0,
        max_tokens=500,
    )
    return response.choices[0].message.content


# Without CoT, models often get complex reasoning wrong.
# With CoT, accuracy dramatically improves.
problem = (
    "A store has a 20% off sale. A jacket costs $80. "
    "You also have a $10 coupon that applies after the discount. "
    "How much do you pay?"
)
print(solve_with_cot(problem))
```

**Expected output:**

```
Step 1: Calculate the 20% discount on $80
  20% of $80 = 0.20 × 80 = $16

Step 2: Apply the discount
  $80 - $16 = $64

Step 3: Apply the $10 coupon
  $64 - $10 = $54

ANSWER: $54
```

**When to use:** Math, logic, multi-step reasoning, complex analysis.

#### Technique Comparison

| Technique | Examples | Reasoning | Best For |
|-----------|---------|-----------|----------|
| **Zero-shot** | None | None | Simple, well-known tasks |
| **Few-shot** | 2-5 examples | None | Format matching, extraction |
| **Chain-of-Thought** | Optional | Step-by-step | Math, logic, complex reasoning |

---

## Lesson 2.3 — System Prompts and Role Design

### Learning Objectives

- Design effective system prompts.
- Define model personas and constraints.
- Control output format and behavior.

### Step-by-Step Code

```python
# system_prompts.py
import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI()


def ask_with_persona(persona: str, question: str) -> str:
    """Use different system prompts to control behavior."""
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": persona},
            {"role": "user", "content": question},
        ],
        temperature=0.7,
        max_tokens=200,
    )
    return response.choices[0].message.content


question = "Explain what an API is."

# Different personas give completely different answers
personas = {
    "5-year-old": "Explain everything as if talking to a 5-year-old. Use simple words and fun analogies.",
    "Expert": "You are a senior software architect. Be precise and technical. Use proper terminology.",
    "Pirate": "You are a pirate. Explain everything using pirate slang and nautical metaphors. Arrr!",
}

for name, persona in personas.items():
    print(f"\n{'='*50}")
    print(f"Persona: {name}")
    print(f"{'='*50}")
    print(ask_with_persona(persona, question))
```

#### Effective System Prompt Template

```python
SYSTEM_PROMPT = """You are a {role} specializing in {domain}.

## Your behavior:
- {behavior_1}
- {behavior_2}
- {behavior_3}

## Response format:
{format_instructions}

## Rules:
- NEVER {constraint_1}
- ALWAYS {constraint_2}
- If you don't know something, say "I don't know" instead of guessing.
"""

# Example: Code review assistant
CODE_REVIEW_PROMPT = """You are a senior Python code reviewer.

## Your behavior:
- Review code for bugs, performance, and readability
- Suggest specific improvements with code examples
- Be constructive, not critical

## Response format:
Use this structure:
### Issues Found
- [SEVERITY: HIGH/MEDIUM/LOW] Description

### Suggested Improvements
- Improvement with code snippet

### Overall Assessment
Brief summary (1-2 sentences)

## Rules:
- NEVER rewrite the entire code — only suggest changes
- ALWAYS explain WHY a change is needed, not just what to change
- If the code is good, say so
"""
```

---

## Lesson 2.4 — Structured Output (JSON Mode)

### Learning Objectives

- Get LLMs to return structured data (JSON).
- Use JSON mode and response format parameter.
- Parse LLM output reliably.

### Step-by-Step Code

#### Method 1: Instruction-Based JSON

```python
# json_output.py
import os
import json
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI()


def extract_entities(text: str) -> dict:
    """Extract structured entities from text as JSON."""
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {
                "role": "system",
                "content": (
                    "Extract entities from the user's text. "
                    "Respond with ONLY valid JSON in this exact format:\n"
                    '{"people": [...], "places": [...], "dates": [...]}\n'
                    "If a category has no matches, use an empty list."
                ),
            },
            {"role": "user", "content": text},
        ],
        temperature=0,
        max_tokens=200,
    )

    # Parse the JSON response
    raw = response.choices[0].message.content.strip()

    # Remove markdown code blocks if present
    if raw.startswith("```"):
        raw = raw.split("\n", 1)[1].rsplit("```", 1)[0]

    return json.loads(raw)


# Test
result = extract_entities(
    "John met Sarah in Paris on January 15th, 2025. "
    "They later traveled to Tokyo with their friend Mike."
)
print(json.dumps(result, indent=2))
```

**Output:**

```json
{
  "people": ["John", "Sarah", "Mike"],
  "places": ["Paris", "Tokyo"],
  "dates": ["January 15th, 2025"]
}
```

#### Method 2: OpenAI JSON Mode (Guaranteed Valid JSON)

```python
# json_mode.py
import os
import json
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI()


def analyze_product_review(review: str) -> dict:
    """Analyze a product review and return structured JSON."""
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {
                "role": "system",
                "content": (
                    "Analyze the product review. Return a JSON object with:\n"
                    "- sentiment: 'positive', 'negative', or 'mixed'\n"
                    "- score: 1-5 rating\n"
                    "- pros: list of positive points\n"
                    "- cons: list of negative points\n"
                    "- summary: one-sentence summary"
                ),
            },
            {"role": "user", "content": review},
        ],
        temperature=0,
        response_format={"type": "json_object"},  # ← Forces valid JSON output
        max_tokens=300,
    )

    return json.loads(response.choices[0].message.content)


review = """
The laptop is incredibly fast and the display is gorgeous. Battery life 
easily lasts 10 hours. However, the keyboard feels mushy and the trackpad 
is too small. For the price, I expected better build quality. The webcam 
is also terrible. Overall decent but not worth the premium price.
"""

result = analyze_product_review(review)
print(json.dumps(result, indent=2))
```

**Output:**

```json
{
  "sentiment": "mixed",
  "score": 3,
  "pros": [
    "Incredibly fast performance",
    "Gorgeous display",
    "10-hour battery life"
  ],
  "cons": [
    "Mushy keyboard",
    "Small trackpad",
    "Poor build quality for the price",
    "Terrible webcam"
  ],
  "summary": "A fast laptop with a great display but undermined by poor keyboard, trackpad, and build quality at its price point."
}
```

> **Important:** `response_format={"type": "json_object"}` guarantees the output is valid JSON. You must mention "JSON" in your prompt for this to work.

---

## Lesson 2.5 — Advanced Prompt Patterns

### Learning Objectives

- Use prompt chaining for complex tasks.
- Apply the "Act As" pattern for expert behavior.
- Implement self-correction prompts.

### Prompt Chaining

Break a complex task into multiple LLM calls, where each call's output feeds into the next.

```python
# prompt_chaining.py
import os
import json
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI()


def chat(system: str, user: str, temp: float = 0.7) -> str:
    """Helper function for quick chat completions."""
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        temperature=temp,
        max_tokens=500,
    )
    return response.choices[0].message.content


def analyze_and_improve_text(text: str) -> dict:
    """
    Multi-step prompt chain:
    1. Analyze the text for issues
    2. Rewrite the text
    3. Compare original vs improved
    """
    # Step 1: Analyze
    analysis = chat(
        system="You are an expert editor. Analyze the text for grammar, clarity, and tone issues.",
        user=f"Analyze this text:\n\n{text}",
    )
    print("Step 1 — Analysis:")
    print(analysis)

    # Step 2: Rewrite (using analysis as context)
    improved = chat(
        system="You are an expert editor. Rewrite the text to fix all issues found in the analysis.",
        user=f"Original text:\n{text}\n\nAnalysis:\n{analysis}\n\nRewrite the text:",
    )
    print("\nStep 2 — Improved:")
    print(improved)

    # Step 3: Compare
    comparison = chat(
        system=(
            "Compare the original and improved text. "
            "Return JSON with: changes_made (list), readability_improvement (1-10), "
            "tone_shift (string)"
        ),
        user=f"Original:\n{text}\n\nImproved:\n{improved}",
        temp=0,
    )
    print("\nStep 3 — Comparison:")
    print(comparison)

    return {"analysis": analysis, "improved": improved, "comparison": comparison}


# Test
text = "the product are very good and i think everyone should definately buy it cuz its cheap and works good"
analyze_and_improve_text(text)
```

### Self-Correction Pattern

Ask the model to critique and improve its own output.

```python
# self_correction.py
import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI()


def generate_with_self_correction(task: str) -> str:
    """
    Two-pass generation:
    1. Generate initial response
    2. Critique and improve it
    """
    # Pass 1: Initial generation
    messages = [
        {"role": "system", "content": "You are a Python expert."},
        {"role": "user", "content": task},
    ]

    response_1 = client.chat.completions.create(
        model="gpt-4o-mini", messages=messages, temperature=0.7, max_tokens=500
    )
    initial = response_1.choices[0].message.content

    # Pass 2: Self-critique and improvement
    messages.append({"role": "assistant", "content": initial})
    messages.append({
        "role": "user",
        "content": (
            "Review your response above. Check for:\n"
            "1. Correctness — any bugs or logical errors?\n"
            "2. Edge cases — did you handle empty inputs, None, etc.?\n"
            "3. Best practices — is the code Pythonic?\n"
            "4. Documentation — are there docstrings?\n\n"
            "If there are issues, provide the corrected version. "
            "If it's already good, say 'No changes needed' and explain why."
        ),
    })

    response_2 = client.chat.completions.create(
        model="gpt-4o-mini", messages=messages, temperature=0.3, max_tokens=800
    )
    corrected = response_2.choices[0].message.content

    return f"=== Initial ===\n{initial}\n\n=== After Self-Review ===\n{corrected}"


print(generate_with_self_correction(
    "Write a Python function that finds the second largest number in a list."
))
```

---

## Practice Problems — Part 2

### Problem 1 (Easy): Sentiment Classifier

**Task:** Write a zero-shot prompt that classifies customer reviews as `POSITIVE`, `NEGATIVE`, `NEUTRAL`, or `MIXED`. Test with 5 different reviews.

<details>
<summary><strong>Solution</strong></summary>

```python
import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI()


def classify_sentiment(review: str) -> str:
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a sentiment classifier. Classify the customer review "
                    "as exactly one of: POSITIVE, NEGATIVE, NEUTRAL, or MIXED. "
                    "Respond with ONLY the label, nothing else."
                ),
            },
            {"role": "user", "content": review},
        ],
        temperature=0,
        max_tokens=5,
    )
    return response.choices[0].message.content.strip()


reviews = [
    "Best purchase I've ever made! Absolutely love it!",
    "Terrible quality. Broke after 2 days. Want a refund.",
    "It arrived on time.",
    "Great features but the price is way too high.",
    "It's okay. Does what it says.",
]

for review in reviews:
    sentiment = classify_sentiment(review)
    print(f"{sentiment:10s} → {review}")
```

**Explanation:**
- `temperature=0` ensures consistent classification.
- `max_tokens=5` prevents the model from generating extra text.
- The system prompt is very explicit about the allowed labels.

</details>

---

### Problem 2 (Easy): Few-Shot Email Categorizer

**Task:** Use few-shot prompting to categorize emails into: `SUPPORT`, `SALES`, `BILLING`, `SPAM`. Provide 2 examples of each category, then classify new emails.

<details>
<summary><strong>Solution</strong></summary>

```python
import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI()


def categorize_email(email_text: str) -> str:
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {
                "role": "system",
                "content": (
                    "Categorize emails into: SUPPORT, SALES, BILLING, or SPAM. "
                    "Respond with only the category label."
                ),
            },
            # Few-shot examples
            {"role": "user", "content": "My account is locked and I can't log in."},
            {"role": "assistant", "content": "SUPPORT"},
            {"role": "user", "content": "The app crashes when I upload photos."},
            {"role": "assistant", "content": "SUPPORT"},
            {"role": "user", "content": "Can I get a demo of the enterprise plan?"},
            {"role": "assistant", "content": "SALES"},
            {"role": "user", "content": "What's the pricing for 50 users?"},
            {"role": "assistant", "content": "SALES"},
            {"role": "user", "content": "I was charged twice this month."},
            {"role": "assistant", "content": "BILLING"},
            {"role": "user", "content": "Where can I download my invoice?"},
            {"role": "assistant", "content": "BILLING"},
            {"role": "user", "content": "Congratulations! You've won $1M!"},
            {"role": "assistant", "content": "SPAM"},
            {"role": "user", "content": "Click here for free gift cards!!!"},
            {"role": "assistant", "content": "SPAM"},
            # Actual email to classify
            {"role": "user", "content": email_text},
        ],
        temperature=0,
        max_tokens=5,
    )
    return response.choices[0].message.content.strip()


# Test
test_emails = [
    "I'd like to upgrade to the business plan. Who should I talk to?",
    "I keep getting error 500 when saving my profile.",
    "Your refund policy says 30 days but my charge is from yesterday.",
    "URGENT: Verify your account or lose access forever!",
]

for email in test_emails:
    category = categorize_email(email)
    print(f"{category:10s} → {email}")
```

**Explanation:**
- 8 examples (2 per category) teach the model the boundaries.
- Few-shot examples go in the messages array as user/assistant pairs.
- The model learns the pattern and applies it to new inputs.

</details>

---

### Problem 3 (Medium): JSON Data Extractor

**Task:** Create a function that takes a product listing text and returns structured JSON with: `name`, `price`, `currency`, `features` (list), `availability` (bool). Use JSON mode.

<details>
<summary><strong>Solution</strong></summary>

```python
import os
import json
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI()


def extract_product_info(listing: str) -> dict:
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {
                "role": "system",
                "content": (
                    "Extract product information from the listing text. "
                    "Return JSON with these exact keys:\n"
                    "- name (string): product name\n"
                    "- price (number): numeric price\n"
                    "- currency (string): e.g., 'USD', 'EUR'\n"
                    "- features (array): list of key features\n"
                    "- availability (boolean): whether it's in stock\n"
                    "If information is not mentioned, use null."
                ),
            },
            {"role": "user", "content": listing},
        ],
        temperature=0,
        response_format={"type": "json_object"},
        max_tokens=300,
    )
    return json.loads(response.choices[0].message.content)


listing = """
UltraBook Pro 16 — $1,299.99
Now available! Our most powerful laptop yet.
Features:
- M3 Pro chip with 12-core CPU
- 18GB unified memory
- 512GB SSD storage
- 16-inch Liquid Retina XDR display
- Up to 22 hours of battery life
Free shipping. In stock and ready to ship.
"""

result = extract_product_info(listing)
print(json.dumps(result, indent=2))
```

**Explanation:**
- `response_format={"type": "json_object"}` guarantees valid JSON output.
- The system prompt specifies exact keys and data types.
- `temperature=0` ensures consistent extraction.
- Using `null` for missing fields prevents the model from guessing.

</details>

---

### Problem 4 (Medium): Chain-of-Thought Problem Solver

**Task:** Build a function that solves word problems using chain-of-thought. It should return both the step-by-step reasoning and the final answer as separate values.

<details>
<summary><strong>Solution</strong></summary>

```python
import os
import json
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI()


def solve_word_problem(problem: str) -> dict:
    """Solve a word problem with CoT reasoning, returning steps and answer."""
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {
                "role": "system",
                "content": (
                    "You solve word problems step by step. "
                    "Return JSON with:\n"
                    '- "steps": list of reasoning steps (strings)\n'
                    '- "answer": the final numeric answer\n'
                    '- "unit": the unit of the answer (e.g., "dollars", "miles")\n'
                    '- "confidence": "high", "medium", or "low"'
                ),
            },
            {
                "role": "user",
                "content": f"Solve this step by step:\n{problem}",
            },
        ],
        temperature=0,
        response_format={"type": "json_object"},
        max_tokens=500,
    )

    return json.loads(response.choices[0].message.content)


# Test
problems = [
    "A train travels at 60 mph for 2.5 hours, then at 80 mph for 1.5 hours. "
    "What is the total distance traveled?",

    "A bakery makes 240 cookies. They pack them into boxes of 12. "
    "They sell 15 boxes in the morning and 8 boxes in the afternoon. "
    "How many cookies are left unpacked or unsold?",
]

for problem in problems:
    print(f"\nProblem: {problem}")
    result = solve_word_problem(problem)
    for i, step in enumerate(result["steps"], 1):
        print(f"  Step {i}: {step}")
    print(f"  Answer: {result['answer']} {result['unit']} (confidence: {result['confidence']})")
```

**Explanation:**
- JSON mode + CoT gives us both structured data and reasoning.
- `steps` lets us show the work to the user (important for trust).
- `confidence` helps us decide whether to trust the answer.
- Temperature 0 ensures deterministic reasoning.

</details>

---

### Problem 5 (Real-World): Prompt Template Library

**Task:** Build a `PromptTemplate` class that supports variables, system prompts, and output format enforcement. Create templates for: email drafting, code review, and data extraction.

<details>
<summary><strong>Solution</strong></summary>

```python
import os
import json
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()


class PromptTemplate:
    """
    Reusable prompt template with variable substitution.

    Supports:
    - Named variables with {variable_name} syntax
    - System prompt
    - JSON output mode
    - Temperature presets
    """

    def __init__(
        self,
        name: str,
        system: str,
        user_template: str,
        temperature: float = 0.7,
        json_mode: bool = False,
        max_tokens: int = 500,
    ):
        self.name = name
        self.system = system
        self.user_template = user_template
        self.temperature = temperature
        self.json_mode = json_mode
        self.max_tokens = max_tokens
        self.client = OpenAI()

    def run(self, **kwargs) -> str:
        """Execute the template with the given variables."""
        # Substitute variables
        user_content = self.user_template.format(**kwargs)

        params = {
            "model": "gpt-4o-mini",
            "messages": [
                {"role": "system", "content": self.system},
                {"role": "user", "content": user_content},
            ],
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }

        if self.json_mode:
            params["response_format"] = {"type": "json_object"}

        response = self.client.chat.completions.create(**params)
        result = response.choices[0].message.content

        if self.json_mode:
            return json.loads(result)
        return result


# ── Template 1: Email Drafter ──
email_drafter = PromptTemplate(
    name="Email Drafter",
    system=(
        "You write professional emails. Match the requested tone. "
        "Include a subject line. Keep emails concise."
    ),
    user_template=(
        "Draft an email:\n"
        "To: {recipient}\n"
        "Purpose: {purpose}\n"
        "Tone: {tone}\n"
        "Key points: {key_points}"
    ),
    temperature=0.7,
)

# ── Template 2: Code Reviewer ──
code_reviewer = PromptTemplate(
    name="Code Reviewer",
    system=(
        "You are a senior developer. Review code for bugs, performance, "
        "and readability. Return JSON with: issues (list of {severity, description, line}), "
        "suggestions (list), overall_score (1-10)."
    ),
    user_template="Review this {language} code:\n\n```{language}\n{code}\n```",
    temperature=0,
    json_mode=True,
)

# ── Template 3: Data Extractor ──
data_extractor = PromptTemplate(
    name="Data Extractor",
    system=(
        "Extract the requested fields from the text. "
        "Return JSON with the specified fields. Use null for missing data."
    ),
    user_template="Extract these fields: {fields}\n\nFrom this text:\n{text}",
    temperature=0,
    json_mode=True,
)


# ── Usage ──

# Email
print("=== Email ===")
print(email_drafter.run(
    recipient="Engineering Team",
    purpose="Announce new code review policy",
    tone="friendly but professional",
    key_points="All PRs need 2 approvals, use the new review template, starts Monday",
))

# Code Review
print("\n=== Code Review ===")
review = code_reviewer.run(
    language="python",
    code='def add(a, b):\n  return a + b\n\nresult = add("1", 2)',
)
print(json.dumps(review, indent=2))

# Data Extraction
print("\n=== Data Extraction ===")
data = data_extractor.run(
    fields="company_name, founding_year, headquarters, ceo",
    text="Apple Inc. was founded in 1976 by Steve Jobs, Steve Wozniak, and Ronald Wayne. "
         "Headquartered in Cupertino, California, the company is now led by CEO Tim Cook.",
)
print(json.dumps(data, indent=2))
```

**Explanation:**
- Templates are reusable — define once, use with different data.
- `{variable_name}` in `user_template` gets replaced by `kwargs`.
- `json_mode=True` auto-parses the response as JSON.
- This pattern is the foundation of what LangChain does (you'll learn that in Part 7).

</details>

---

## Summary — Part 2

| Concept | Key Takeaway |
|---------|-------------|
| **Zero-shot** | No examples — just instructions. Good for common tasks. |
| **Few-shot** | 2-5 examples teach the model a specific pattern. |
| **Chain-of-thought** | "Think step by step" dramatically improves reasoning. |
| **System prompt** | Defines the model's role, rules, and output format. |
| **JSON mode** | `response_format={"type": "json_object"}` guarantees valid JSON. |
| **Prompt chaining** | Break complex tasks into multiple sequential LLM calls. |
| **Self-correction** | Ask the model to critique and improve its own output. |
| **Templates** | Reusable prompts with variable substitution. |

**Next:** In Part 3, you'll explore the **OpenAI API in depth** — streaming, function calling, vision, and audio.
