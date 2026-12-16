# AI Agentic Design Patterns with AutoGen

## Course Overview

**AutoGen** is a **multi-agent conversational framework** (by Microsoft) for quickly creating multiple agents with different **roles, personas, tasks, and capabilities**, and combining them into complex AI applications using agentic design patterns.

**Motivating example:** analyzing financial data means writing code to collect share prices, analyzing them, and writing a report, which could take a person days. A multi-agent system can split this across agents acting as a **researcher, data collector, co-writer, and executor**, which iteratively **review, critique, and improve** the result until it meets your standard.

### Course Roadmap

| Lesson | Pattern / Concept | Example |
|---|---|---|
| 1 | **Conversable agent** and two-agent chat | Two stand-up comedians |
| 2 | **Sequential chats**: agents complete a list of tasks step by step | Customer onboarding |
| 3 | **Reflection** + **nested chats** | Writing a blog post |
| 4 | **Tool use** + nested chats | Conversational chess game |
| 5 | **Coding & code execution** + tool use | Financial analysis |
| 6 | **Group chat** + **planning** | Generating a detailed report |

### Key Patterns at a Glance

- **Sequential chat:** a series of conversations that run one after another to carry out tasks in order.
- **Nested chat:** when an agent gets a task, it calls other agents and iterates with them before returning a result.
  > If you, the developer, are a manager of agents, nested chat means an agent you manage **also manages its own agents**.
- **Tool use:** give an agent a user-defined function to call (for example, a function that checks whether a chess move is legal).
- **Code writing & execution:** when no predefined function exists, the agent writes the code it needs and runs it, ideally in a **sandbox**, after checking it for correctness.
- **Group chat with planning:** for complex tasks that need a sequence of actions (gathering data, analyzing, writing, revising), a **planning agent** is added to control how work flows between agents.

---

## Lesson 1: Multi-Agent Conversation and Stand-up Comedy

### What Is an Agent in AutoGen?

An **agent** is an entity that can act on behalf of human intent. It can:

- Send and receive messages.
- Perform actions.
- Generate replies.
- Interact with other agents.

### `ConversableAgent`

AutoGen's built-in agent class. It **unifies different types of agents under one programming abstraction**, with built-in components that can each be switched on/off and customized:

| Component | Purpose |
|---|---|
| LLM configuration | Generate replies with a list of LLM configs |
| Code execution | Run code the agent writes |
| Function / tool execution | Call user-defined functions |
| Human-in-the-loop | Ask a human for input |
| Termination check | Decide when to stop replying |

The same interface is used to create agents with **very different roles**.

### Setup

```python
from utils import get_openai_api_key

OPENAI_API_KEY = get_openai_api_key()
llm_config = {"model": "gpt-3.5-turbo"}
```

### Creating a Single Agent

```python
from autogen import ConversableAgent

agent = ConversableAgent(
    name="chatbot",
    llm_config=llm_config,
    human_input_mode="NEVER",
)
```

- `llm_config`: lets the agent use the LLM to generate replies.
- `human_input_mode`: controls when the agent asks a human for input.

| Mode | Behavior |
|---|---|
| `"NEVER"` | Never asks a human; replies come only from the LLM. |
| `"ALWAYS"` | Always asks a human for input before trying to reply on its own. |
| `"TERMINATE"` | Asks a human only when a termination condition is reached. |

More settings, like code execution and function execution configs, can be added later.

### `generate_reply()` Is Stateless

```python
reply = agent.generate_reply(
    messages=[{"content": "Tell me a joke.", "role": "user"}]
)
print(reply)
# Why did the scarecrow win an award? Because he was outstanding in his field.
```

Calling it again with `"Repeat the joke."` **won't** repeat the joke:

```python
reply = agent.generate_reply(
    messages=[{"content": "Repeat the joke.", "role": "user"}]
)
```

> [!IMPORTANT]
> `generate_reply()` **doesn't change the agent's internal state**. Each call is fresh, so the agent doesn't know it replied before. That's useful for generating independent replies, but to **maintain state** across a series of tasks you need a **conversation between agents**.

---

## Two-Agent Conversation

### Creating the Agents

```python
cathy = ConversableAgent(
    name="cathy",
    system_message="Your name is Cathy and you are a stand-up comedian.",
    llm_config=llm_config,
    human_input_mode="NEVER",
)

joe = ConversableAgent(
    name="joe",
    system_message="Your name is Joe and you are a stand-up comedian. "
    "Start the next joke from the punchline of the previous joke.",
    llm_config=llm_config,
    human_input_mode="NEVER",
)
```

- The **system message** customizes each agent's behavior and persona.
- Without one, the agent behaves as a **generic assistant**.
- Joe gets an extra instruction about *how to continue the conversation*.

### Starting the Chat

```python
chat_result = joe.initiate_chat(
    recipient=cathy,
    message="I'm Joe. Cathy, let's keep the jokes rolling.",
    max_turns=2,
)
```

- `initiate_chat()` is called on the agent that **starts** the conversation.
- `recipient`: the agent to talk to.
- `message`: the opening message.
- `max_turns=2`: stop after two rounds of back-and-forth.

**Result:** Cathy tells a joke ("Why did the math book look sad? Because it had too many problems."), and Joe follows his instruction and builds his next joke from her punchline.

---

## Inspecting the Chat Result

### Chat History

```python
import pprint

pprint.pprint(chat_result.chat_history)
```

Shows every message exchanged, in order: Joe → Cathy → Joe → Cathy.

### Cost

```python
pprint.pprint(chat_result.cost)
```

Shows token usage and dollar cost. In the example: **219 prompt tokens + 97 completion tokens = 316 total tokens** on GPT-3.5 Turbo.

### Summary

```python
pprint.pprint(chat_result.summary)
```

By default, the summary is just the **last message** of the conversation.

To get a real summary, use a different `summary_method`:

```python
chat_result = joe.initiate_chat(
    cathy,
    message="I'm Joe. Cathy, let's keep the jokes rolling.",
    max_turns=2,
    summary_method="reflection_with_llm",
    summary_prompt="Summarize the conversation",
)
```

With `reflection_with_llm`, the LLM is called **after** the conversation with the summary prompt and produces a new summary, for example: *"The conversation was focused on sharing jokes and puns between Joe and Cathy…"*

> [!NOTE]
> Re-running produced the **same conversation** because AutoGen **caches** LLM responses by default: the same input gives the same output.

---

## Termination Conditions

`max_turns` only works if you know in advance how long the conversation should be. A more flexible option is **`is_termination_msg`**, a **boolean function** that takes a message and returns whether the conversation should end.

```python
cathy = ConversableAgent(
    name="cathy",
    system_message="Your name is Cathy and you are a stand-up comedian. "
    "When you're ready to end the conversation, say 'I gotta go'.",
    llm_config=llm_config,
    human_input_mode="NEVER",
    is_termination_msg=lambda msg: "I gotta go" in msg["content"],
)

joe = ConversableAgent(
    name="joe",
    system_message="Your name is Joe and you are a stand-up comedian. "
    "When you're ready to end the conversation, say 'I gotta go'.",
    llm_config=llm_config,
    human_input_mode="NEVER",
    is_termination_msg=lambda msg: "I gotta go" in msg["content"],
)

chat_result = joe.initiate_chat(
    recipient=cathy,
    message="I'm Joe. Cathy, let's keep the jokes rolling.",
)
```

How it works:

1. The **system message** tells each agent to say "I gotta go" when it wants to stop.
2. `is_termination_msg` is set on **each agent**.
3. Each agent checks the messages it **receives** from the other agent.
4. When it sees "I gotta go", it **stops replying**.

**Result:** the conversation ran for more turns than before and ended naturally when Joe said, *"Thanks for the laughs. I gotta go."*

---

## Continuing a Conversation (State Is Preserved)

Unlike `generate_reply()`, agents in a conversation **remember** what happened:

```python
cathy.send(message="What's the last joke we talked about?", recipient=joe)
```

Joe replies correctly: *"The last joke we talked about was the scarecrow winning an award because he was outstanding in his field."* Then Cathy says "I gotta go," and Joe stops replying, so the termination condition still applies.

---

## Key Takeaways

- **AutoGen** is a multi-agent conversational framework where agents with different roles collaborate through conversations.
- **`ConversableAgent`** is the core building block, with switchable components for LLMs, code execution, tools, human input, and termination.
- **`human_input_mode`** controls human involvement: `NEVER`, `ALWAYS`, or `TERMINATE`.
- **System messages** define each agent's persona and behavior.
- **`generate_reply()`** is stateless; **conversations** (`initiate_chat`, `send`) maintain state.
- **`initiate_chat()`** starts a conversation; `max_turns` caps its length.
- **`ChatResult`** exposes `chat_history`, `cost` (tokens and dollars), and `summary`.
- **`summary_method="reflection_with_llm"`** produces an LLM-written summary instead of just the last message.
- **`is_termination_msg`** gives flexible, content-based stopping, checked by each agent on the messages it receives.
- **Caching** makes repeated runs with the same input return the same output.
