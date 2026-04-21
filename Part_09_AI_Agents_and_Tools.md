# Part 9: AI Agents and Tools

---

## Lesson 9.1 — What Are AI Agents?

### Learning Objectives

- Understand how agents differ from simple chains.
- Learn the ReAct (Reason + Act) pattern.
- Know when to use agents vs chains.

### Concept Explanation

An **AI agent** is an LLM-powered system that can **reason**, **plan**, and **take actions** using tools. Unlike a chain (which follows a fixed path), an agent decides what to do at each step.

```
Chain:  Input → Step 1 → Step 2 → Step 3 → Output   (fixed path)
Agent:  Input → Think → Act → Observe → Think → Act → ... → Output  (dynamic)
```

#### The ReAct Pattern

```
User: "What's the weather in the capital of France?"

Agent thinking:
  Thought: I need to know the capital of France first.
  Action: search("capital of France")
  Observation: Paris is the capital of France.

  Thought: Now I need the weather in Paris.
  Action: get_weather("Paris")
  Observation: 18°C, partly cloudy.

  Thought: I have all the information needed.
  Final Answer: The weather in Paris, the capital of France, is 18°C and partly cloudy.
```

#### Agents vs Chains

| Feature | Chain | Agent |
|---------|-------|-------|
| **Path** | Fixed, predetermined | Dynamic, decided at runtime |
| **Tools** | None or fixed sequence | Chooses which tools to use |
| **Reasoning** | Follows instructions | Plans and reasons |
| **Best for** | Predictable workflows | Complex, multi-step tasks |
| **Risk** | Low (predictable) | Higher (may loop or fail) |

---

## Lesson 9.2 — Building an Agent from Scratch

### Learning Objectives

- Build a simple agent loop without any framework.
- Understand the core agent architecture.

### Step-by-Step Code

```python
# agent_from_scratch.py
import os
import json
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI()


# ── Define Tools ──

def calculator(expression: str) -> str:
    """Evaluate a mathematical expression."""
    try:
        allowed = set("0123456789+-*/.() ")
        if all(c in allowed for c in expression):
            return str(eval(expression))
        return "Error: Invalid expression"
    except Exception as e:
        return f"Error: {e}"


def search_knowledge(query: str) -> str:
    """Search a simple knowledge base."""
    knowledge = {
        "python": "Python is a high-level programming language created in 1991.",
        "javascript": "JavaScript is the language of the web, created in 1995.",
        "fastapi": "FastAPI is a modern Python web framework by Sebastián Ramírez.",
        "docker": "Docker is a platform for containerizing applications.",
    }
    query_lower = query.lower()
    for key, value in knowledge.items():
        if key in query_lower:
            return value
    return f"No information found for: {query}"


def get_current_time() -> str:
    """Get the current date and time."""
    from datetime import datetime
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


# ── Tool definitions for the LLM ──

tools = [
    {
        "type": "function",
        "function": {
            "name": "calculator",
            "description": "Evaluate a math expression. Use for any calculations.",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {"type": "string", "description": "Math expression (e.g., '2 + 3 * 4')"},
                },
                "required": ["expression"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_knowledge",
            "description": "Search for information about a topic.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Topic to search for"},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_current_time",
            "description": "Get the current date and time.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
]

TOOL_MAP = {
    "calculator": calculator,
    "search_knowledge": search_knowledge,
    "get_current_time": get_current_time,
}


# ── The Agent Loop ──

def run_agent(user_message: str, max_iterations: int = 5) -> str:
    """
    Run a simple agent loop.

    The agent can:
    1. Decide to use a tool
    2. Receive the tool result
    3. Decide to use another tool or give a final answer
    """
    messages = [
        {
            "role": "system",
            "content": (
                "You are a helpful assistant with access to tools. "
                "Use tools when needed to answer questions accurately. "
                "Think step by step."
            ),
        },
        {"role": "user", "content": user_message},
    ]

    for iteration in range(max_iterations):
        print(f"\n--- Iteration {iteration + 1} ---")

        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=messages,
            tools=tools,
            tool_choice="auto",
        )

        message = response.choices[0].message

        # If no tool calls, the agent is done
        if not message.tool_calls:
            print(f"✅ Final answer ready")
            return message.content

        # Process tool calls
        messages.append(message)

        for tool_call in message.tool_calls:
            func_name = tool_call.function.name
            func_args = json.loads(tool_call.function.arguments)

            print(f"🔧 Tool: {func_name}({func_args})")

            # Execute the tool
            result = TOOL_MAP[func_name](**func_args)
            print(f"   Result: {result}")

            messages.append({
                "role": "tool",
                "tool_call_id": tool_call.id,
                "content": str(result),
            })

    return "Agent reached maximum iterations without a final answer."


# ── Test ──

print("=" * 60)
print(run_agent("What is 15% of 250, and what time is it?"))

print("\n" + "=" * 60)
print(run_agent("Tell me about Python and calculate 2^10"))

print("\n" + "=" * 60)
print(run_agent("What's the square root of 144?"))
```

---

## Lesson 9.3 — LangChain Agents

### Learning Objectives

- Build agents using LangChain.
- Create custom tools.
- Use the AgentExecutor.

### Step-by-Step Code

```python
# langchain_agent.py
import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain.agents import create_tool_calling_agent, AgentExecutor

load_dotenv()


# ── Define custom tools ──

@tool
def calculator(expression: str) -> str:
    """Evaluate a mathematical expression. Use for any calculations."""
    try:
        allowed = set("0123456789+-*/.() ")
        if all(c in allowed for c in expression):
            return str(eval(expression))
        return "Invalid expression"
    except Exception as e:
        return f"Error: {e}"


@tool
def word_counter(text: str) -> str:
    """Count the number of words, sentences, and characters in text."""
    words = len(text.split())
    sentences = text.count('.') + text.count('!') + text.count('?')
    chars = len(text)
    return f"Words: {words}, Sentences: {sentences}, Characters: {chars}"


@tool
def string_reverser(text: str) -> str:
    """Reverse a string. Useful for palindrome checks or text manipulation."""
    return text[::-1]


# ── Create the agent ──

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
tools = [calculator, word_counter, string_reverser]

prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant with access to tools. Use them when needed."),
    MessagesPlaceholder("chat_history", optional=True),
    ("user", "{input}"),
    MessagesPlaceholder("agent_scratchpad"),  # Required for agent reasoning
])

agent = create_tool_calling_agent(llm, tools, prompt)
agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True)

# ── Run ──

result = agent_executor.invoke({"input": "What is 25 * 4 + 10?"})
print(f"\nAnswer: {result['output']}")

result = agent_executor.invoke({
    "input": "Count the words in 'Hello world this is a test' and then reverse that sentence."
})
print(f"\nAnswer: {result['output']}")
```

---

## Lesson 9.4 — Building Practical Tools

### Step-by-Step Code

```python
# practical_tools.py
import os
import json
import requests
from datetime import datetime
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain.agents import create_tool_calling_agent, AgentExecutor

load_dotenv()


@tool
def web_search(query: str) -> str:
    """Search the web for current information. Use when you need up-to-date facts."""
    # Simulated — in production, use SerpAPI, Tavily, or Brave Search
    return f"Search results for '{query}': [Simulated result — integrate a real search API]"


@tool
def read_file(file_path: str) -> str:
    """Read the contents of a text file."""
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()
        if len(content) > 2000:
            return content[:2000] + "\n...(truncated)"
        return content
    except FileNotFoundError:
        return f"File not found: {file_path}"
    except Exception as e:
        return f"Error reading file: {e}"


@tool
def write_file(file_path: str, content: str) -> str:
    """Write content to a file. Creates the file if it doesn't exist."""
    try:
        with open(file_path, 'w', encoding='utf-8') as f:
            f.write(content)
        return f"Successfully wrote {len(content)} characters to {file_path}"
    except Exception as e:
        return f"Error writing file: {e}"


@tool
def python_executor(code: str) -> str:
    """Execute Python code and return the output. Use for data processing and calculations."""
    import io
    import contextlib

    output = io.StringIO()
    try:
        with contextlib.redirect_stdout(output):
            exec(code, {"__builtins__": __builtins__})
        result = output.getvalue()
        return result if result else "Code executed successfully (no output)"
    except Exception as e:
        return f"Error: {e}"


@tool
def current_datetime() -> str:
    """Get the current date and time."""
    return datetime.now().strftime("%A, %B %d, %Y at %I:%M %p")


# ── Agent with practical tools ──

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
tools = [web_search, read_file, write_file, python_executor, current_datetime]

prompt = ChatPromptTemplate.from_messages([
    ("system",
     "You are a powerful AI assistant with tools for file operations, "
     "web search, Python execution, and more. Use tools when needed. "
     "Think step by step for complex tasks."),
    ("user", "{input}"),
    MessagesPlaceholder("agent_scratchpad"),
])

agent = create_tool_calling_agent(llm, tools, prompt)
executor = AgentExecutor(agent=agent, tools=tools, verbose=True, max_iterations=5)

# Test
result = executor.invoke({"input": "What day is it today?"})
print(f"\n{result['output']}")
```

---

## Lesson 9.5 — Agent with Memory

### Step-by-Step Code

```python
# agent_with_memory.py
import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage
from langchain.agents import create_tool_calling_agent, AgentExecutor

load_dotenv()


@tool
def calculator(expression: str) -> str:
    """Evaluate a math expression."""
    try:
        return str(eval(expression))
    except:
        return "Error"


@tool
def knowledge_lookup(topic: str) -> str:
    """Look up information about a topic."""
    db = {
        "python": "Python was created by Guido van Rossum in 1991.",
        "fastapi": "FastAPI was created by Sebastián Ramírez in 2018.",
        "langchain": "LangChain was created by Harrison Chase in 2022.",
    }
    return db.get(topic.lower(), f"No info about {topic}")


llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
tools = [calculator, knowledge_lookup]

prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant with tools. Remember our conversation."),
    MessagesPlaceholder("chat_history"),
    ("user", "{input}"),
    MessagesPlaceholder("agent_scratchpad"),
])

agent = create_tool_calling_agent(llm, tools, prompt)
executor = AgentExecutor(agent=agent, tools=tools, verbose=False)


def chat_with_agent():
    """Interactive agent with conversation memory."""
    history = []
    print("🤖 Agent ready! ('quit' to exit)\n")

    while True:
        user_input = input("You: ").strip()
        if user_input.lower() in ("quit", "exit"):
            break

        result = executor.invoke({
            "input": user_input,
            "chat_history": history,
        })

        print(f"AI: {result['output']}\n")

        history.append(HumanMessage(content=user_input))
        history.append(AIMessage(content=result['output']))


if __name__ == "__main__":
    chat_with_agent()
```

---

## Practice Problems — Part 9

### Problem 1 (Easy): Simple Tool Agent

**Task:** Create a LangChain agent with a `unit_converter` tool that converts between Celsius/Fahrenheit and km/miles.

<details>
<summary><strong>Solution</strong></summary>

```python
import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain.agents import create_tool_calling_agent, AgentExecutor

load_dotenv()


@tool
def unit_converter(value: float, from_unit: str, to_unit: str) -> str:
    """Convert between units. Supports: celsius/fahrenheit, km/miles, kg/lbs."""
    conversions = {
        ("celsius", "fahrenheit"): lambda v: v * 9/5 + 32,
        ("fahrenheit", "celsius"): lambda v: (v - 32) * 5/9,
        ("km", "miles"): lambda v: v * 0.621371,
        ("miles", "km"): lambda v: v * 1.60934,
        ("kg", "lbs"): lambda v: v * 2.20462,
        ("lbs", "kg"): lambda v: v * 0.453592,
    }
    key = (from_unit.lower(), to_unit.lower())
    if key in conversions:
        result = conversions[key](value)
        return f"{value} {from_unit} = {result:.2f} {to_unit}"
    return f"Cannot convert from {from_unit} to {to_unit}"


llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
prompt = ChatPromptTemplate.from_messages([
    ("system", "You convert units. Use the tool for accurate conversions."),
    ("user", "{input}"),
    MessagesPlaceholder("agent_scratchpad"),
])

agent = create_tool_calling_agent(llm, [unit_converter], prompt)
executor = AgentExecutor(agent=agent, tools=[unit_converter], verbose=True)

print(executor.invoke({"input": "Convert 100°F to Celsius"})["output"])
print(executor.invoke({"input": "How many miles is a 10k run?"})["output"])
```

</details>

---

### Problem 2 (Easy): Multi-Tool Agent

**Task:** Create an agent with 3 tools: `get_date`, `random_number`, and `string_length`. Test with a query that requires using multiple tools.

<details>
<summary><strong>Solution</strong></summary>

```python
import os
import random
from datetime import datetime
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain.agents import create_tool_calling_agent, AgentExecutor

load_dotenv()


@tool
def get_date() -> str:
    """Get today's date."""
    return datetime.now().strftime("%B %d, %Y")


@tool
def random_number(min_val: int, max_val: int) -> str:
    """Generate a random number between min and max (inclusive)."""
    return str(random.randint(min_val, max_val))


@tool
def string_length(text: str) -> str:
    """Count the number of characters in a string."""
    return f"'{text}' has {len(text)} characters"


llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
tools = [get_date, random_number, string_length]
prompt = ChatPromptTemplate.from_messages([
    ("system", "Use tools to answer questions accurately."),
    ("user", "{input}"),
    MessagesPlaceholder("agent_scratchpad"),
])

agent = create_tool_calling_agent(llm, tools, prompt)
executor = AgentExecutor(agent=agent, tools=tools, verbose=True)

print(executor.invoke({
    "input": "What's today's date, give me a random number between 1-100, "
             "and how many characters are in the word 'LangChain'?"
})["output"])
```

</details>

---

### Problem 3 (Medium): Agent from Scratch

**Task:** Build a complete agent loop from scratch (no LangChain) with 3 tools and a maximum of 5 iterations. Include logging of each reasoning step.

<details>
<summary><strong>Solution</strong></summary>

```python
import os
import json
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI()


def factorial(n: int) -> str:
    if n < 0: return "Error: negative number"
    result = 1
    for i in range(2, n + 1): result *= i
    return str(result)

def fibonacci(n: int) -> str:
    if n <= 0: return "0"
    a, b = 0, 1
    for _ in range(n - 1): a, b = b, a + b
    return str(b)

def is_prime(n: int) -> str:
    if n < 2: return f"{n} is not prime"
    for i in range(2, int(n**0.5) + 1):
        if n % i == 0: return f"{n} is not prime (divisible by {i})"
    return f"{n} is prime"


tools = [
    {"type": "function", "function": {"name": "factorial", "description": "Calculate n!", "parameters": {"type": "object", "properties": {"n": {"type": "integer"}}, "required": ["n"]}}},
    {"type": "function", "function": {"name": "fibonacci", "description": "Get nth Fibonacci number", "parameters": {"type": "object", "properties": {"n": {"type": "integer"}}, "required": ["n"]}}},
    {"type": "function", "function": {"name": "is_prime", "description": "Check if a number is prime", "parameters": {"type": "object", "properties": {"n": {"type": "integer"}}, "required": ["n"]}}},
]

TOOL_MAP = {"factorial": factorial, "fibonacci": fibonacci, "is_prime": is_prime}


def agent(question: str) -> str:
    messages = [
        {"role": "system", "content": "You are a math assistant. Use tools for calculations. Think step by step."},
        {"role": "user", "content": question},
    ]
    
    log = []
    
    for i in range(5):
        response = client.chat.completions.create(model="gpt-4o-mini", messages=messages, tools=tools)
        msg = response.choices[0].message
        
        if not msg.tool_calls:
            log.append(f"Step {i+1}: Final answer ready")
            return f"{'  '.join(log)}\n\nAnswer: {msg.content}"
        
        messages.append(msg)
        for tc in msg.tool_calls:
            args = json.loads(tc.function.arguments)
            result = TOOL_MAP[tc.function.name](**args)
            log.append(f"Step {i+1}: {tc.function.name}({args}) → {result}")
            messages.append({"role": "tool", "tool_call_id": tc.id, "content": result})
    
    return "Max iterations reached"


print(agent("Is the 10th Fibonacci number prime? What's 7!?"))
```

</details>

---

### Problem 4 (Medium): RAG-Powered Agent

**Task:** Create an agent that has both a `knowledge_search` tool (backed by ChromaDB) and a `calculator` tool. It should be able to answer questions that require both retrieval and computation.

<details>
<summary><strong>Solution</strong></summary>

```python
import os
from dotenv import load_dotenv
import chromadb
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain.agents import create_tool_calling_agent, AgentExecutor

load_dotenv()

# Setup ChromaDB
chroma = chromadb.Client()
collection = chroma.create_collection("agent_kb")
collection.add(
    ids=["1", "2", "3", "4"],
    documents=[
        "The company has 250 employees. Revenue is $10M per year.",
        "The average salary is $80,000. Benefits cost $15,000 per employee.",
        "Office rent is $50,000 per month. Utilities are $5,000 per month.",
        "Marketing budget is 15% of revenue. R&D budget is 20% of revenue.",
    ],
)


@tool
def knowledge_search(query: str) -> str:
    """Search the company knowledge base for information."""
    results = collection.query(query_texts=[query], n_results=2)
    return "\n".join(results["documents"][0])


@tool
def calculator(expression: str) -> str:
    """Calculate a math expression. Use for any numerical computations."""
    try:
        return str(eval(expression))
    except Exception as e:
        return f"Error: {e}"


llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
tools = [knowledge_search, calculator]
prompt = ChatPromptTemplate.from_messages([
    ("system", "You answer business questions. Search the knowledge base first, then calculate if needed."),
    ("user", "{input}"),
    MessagesPlaceholder("agent_scratchpad"),
])

agent = create_tool_calling_agent(llm, tools, prompt)
executor = AgentExecutor(agent=agent, tools=tools, verbose=True)

print(executor.invoke({"input": "What is the total annual cost of employee salaries plus benefits?"})["output"])
print()
print(executor.invoke({"input": "What is the annual marketing budget?"})["output"])
```

</details>

---

### Problem 5 (Real-World): Personal Research Agent

**Task:** Build a research agent that can: search a knowledge base, perform calculations, read files, and generate reports. Give it a research question and let it work.

<details>
<summary><strong>Solution</strong></summary>

```python
import os
from pathlib import Path
from datetime import datetime
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain.agents import create_tool_calling_agent, AgentExecutor

load_dotenv()


@tool
def search_web(query: str) -> str:
    """Search for information. Returns relevant results."""
    # Simulated; in production, integrate Tavily, Brave, or SerpAPI
    results = {
        "python popularity": "Python is #1 on TIOBE Index (2025). Used by 12M+ developers.",
        "fastapi growth": "FastAPI has 70K+ GitHub stars. 3rd most popular Python web framework.",
        "ai job market": "AI/ML engineer salaries average $150K-$250K. 40% YoY job growth.",
        "genai trends": "RAG is the dominant pattern for enterprise GenAI. Agent frameworks growing rapidly.",
    }
    for key, value in results.items():
        if any(word in query.lower() for word in key.split()):
            return value
    return f"No results for: {query}"


@tool
def calculator(expression: str) -> str:
    """Calculate a mathematical expression."""
    try:
        return str(eval(expression))
    except:
        return "Error"


@tool
def take_note(title: str, content: str) -> str:
    """Save a research note for later."""
    notes_dir = Path("./research_notes")
    notes_dir.mkdir(exist_ok=True)
    file_path = notes_dir / f"{title.replace(' ', '_').lower()}.md"
    with open(file_path, 'w') as f:
        f.write(f"# {title}\n\n{content}\n\nGenerated: {datetime.now().isoformat()}")
    return f"Note saved to {file_path}"


@tool
def generate_report(topic: str, findings: str) -> str:
    """Generate a structured markdown report from research findings."""
    report = f"""# Research Report: {topic}
Generated: {datetime.now().strftime('%B %d, %Y')}

## Executive Summary
{findings}

## Methodology
This report was compiled using automated research tools including web search and data analysis.

## Recommendations
Based on the findings above, further investigation is recommended for detailed analysis.
"""
    file_path = Path(f"./research_notes/{topic.replace(' ', '_').lower()}_report.md")
    file_path.parent.mkdir(exist_ok=True)
    file_path.write_text(report)
    return f"Report generated and saved to {file_path}"


llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.3)
tools = [search_web, calculator, take_note, generate_report]

prompt = ChatPromptTemplate.from_messages([
    ("system",
     "You are a research assistant. When given a research question:\n"
     "1. Search for relevant information\n"
     "2. Take notes on key findings\n"
     "3. Calculate any needed statistics\n"
     "4. Generate a final report\n"
     "Be thorough and systematic."),
    ("user", "{input}"),
    MessagesPlaceholder("agent_scratchpad"),
])

agent = create_tool_calling_agent(llm, tools, prompt)
executor = AgentExecutor(agent=agent, tools=tools, verbose=True, max_iterations=8)

result = executor.invoke({
    "input": "Research the current state of Python and GenAI. "
             "Find information about Python's popularity, FastAPI's growth, "
             "and the AI job market. Generate a report with your findings."
})
print(f"\n{result['output']}")
```

</details>

---

## Summary — Part 9

| Concept | Key Takeaway |
|---------|-------------|
| **Agent** | LLM that reasons, plans, and uses tools dynamically |
| **ReAct** | Think → Act → Observe → repeat until done |
| **Tool** | A function the agent can call with specific arguments |
| **Agent loop** | Send message → get tool calls → execute → send results → repeat |
| **LangChain @tool** | Decorator to create tools from Python functions |
| **AgentExecutor** | Runs the agent loop with error handling and iteration limits |
| **Agent memory** | Pass `chat_history` for conversation continuity |
| **Max iterations** | Always set a limit to prevent infinite loops |

**Next:** In Part 10, you'll learn **Hugging Face Transformers** — running AI models locally on your machine.
