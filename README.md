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

# Lesson 2: Sequential Chats and Customer Onboarding

## Overview

This lesson uses the **multi-agent design** to finish a task with **multiple dependent steps**. A sequence of agents collaborates to give a new customer a fun **onboarding experience**, with a **human in the loop** acting as the customer.

### Task Decomposition

A typical onboarding procedure has three steps, so the task is split into three sub-tasks:

| # | Sub-task | Goal |
|---|---|---|
| 1 | **Information collection** | Get the customer's name and location |
| 2 | **Interest survey** | Find out which topics they like |
| 3 | **Customer engagement** | Share fun facts, jokes, or stories based on steps 1 and 2 |

Each sub-task depends on the previous one, which makes this a good fit for **sequential chats**.

```mermaid
flowchart LR
    A[Chat 1<br/>Personal Info Agent ↔ Customer] -->|summary: name, location| B[Chat 2<br/>Topic Preference Agent ↔ Customer]
    B -->|summary: interests| C[Chat 3<br/>Customer ↔ Engagement Agent]
```

---

## 1. Creating the Agents

All agents are built with `ConversableAgent`. Their behavior is defined almost entirely through **system messages**.

### A. Personal Information Agent

```python
from autogen import ConversableAgent

onboarding_personal_information_agent = ConversableAgent(
    name="Onboarding Personal Information Agent",
    system_message="""You are a helpful customer onboarding agent,
    you are here to help new customers get started with our product.
    Your job is to gather customer's name and location.
    Do not ask for other information. Return 'TERMINATE'
    when you have gathered all the information.""",
    llm_config=llm_config,
    code_execution_config=False,
    human_input_mode="NEVER",
)
```

### B. Topic Preference Agent

```python
onboarding_topic_preference_agent = ConversableAgent(
    name="Onboarding Topic preference Agent",
    system_message="""You are a helpful customer onboarding agent,
    you are here to help new customers get started with our product.
    Your job is to gather customer's preferences on news topics.
    Do not ask for other information.
    Return 'TERMINATE' when you have gathered all the information.""",
    llm_config=llm_config,
    code_execution_config=False,
    human_input_mode="NEVER",
)
```

### C. Customer Engagement Agent

```python
customer_engagement_agent = ConversableAgent(
    name="Customer Engagement Agent",
    system_message="""You are a helpful customer service agent
    here to provide fun for the customer based on the user's
    personal information and topic preferences.
    This could include fun facts, jokes, or interesting stories.
    Make sure to make it engaging and fun!
    Return 'TERMINATE' when you are done.""",
    llm_config=llm_config,
    code_execution_config=False,
    human_input_mode="NEVER",
    is_termination_msg=lambda msg: "terminate" in msg.get("content").lower(),
)
```

### D. Customer Proxy Agent (Human in the Loop)

```python
customer_proxy_agent = ConversableAgent(
    name="customer_proxy_agent",
    llm_config=False,
    code_execution_config=False,
    human_input_mode="ALWAYS",
    is_termination_msg=lambda msg: "terminate" in msg.get("content").lower(),
)
```

| Agent | `human_input_mode` | Backed By |
|---|---|---|
| Personal info, topic preference, engagement | `"NEVER"` | LLM |
| Customer proxy | `"ALWAYS"` | **A real human** (no LLM) |

> [!NOTE]
> The **customer proxy** stands in for the real customer. With `human_input_mode="ALWAYS"`, every one of its replies is typed by a human. This is how a person joins the conversation **seamlessly**, just like any other agent.

---

## 2. Defining the Sequential Chats

A sequential chat is a **list of two-agent chats** that run one after another.

```python
chats = [
    {
        "sender": onboarding_personal_information_agent,
        "recipient": customer_proxy_agent,
        "message": "Hello, I'm here to help you get started with our product. "
                   "Could you tell me your name and location?",
        "summary_method": "reflection_with_llm",
        "summary_args": {
            "summary_prompt": "Return the customer information "
                              "into as JSON object only: "
                              "{'name': '', 'location': ''}",
        },
        "max_turns": 2,
    },
    {
        "sender": onboarding_topic_preference_agent,
        "recipient": customer_proxy_agent,
        "message": "Great! Could you tell me what topics you are "
                   "interested in reading about?",
        "summary_method": "reflection_with_llm",
        "max_turns": 1,
    },
    {
        "sender": customer_proxy_agent,
        "recipient": customer_engagement_agent,
        "message": "Let's find something fun to read.",
        "summary_method": "reflection_with_llm",
        "max_turns": 1,
    },
]
```

### Anatomy of One Chat

| Key | Purpose |
|---|---|
| `sender` | The agent that sends the kickoff message. |
| `recipient` | The agent that receives it. |
| `message` | The initial message that starts the chat. |
| `max_turns` | Maximum rounds of back-and-forth. |
| `summary_method` | How to summarize this chat for the next one. |
| `summary_args` | Extra options, like a custom `summary_prompt`. |

In each chat, the sender kicks things off, and the two agents go back and forth until `max_turns` is reached **or** a termination message is received.

### The Three Chats

| Chat | Sender → Recipient | `max_turns` | Summary |
|---|---|---|---|
| 1 | Personal Info Agent → Customer | 2 | **Custom prompt**: return name and location as **JSON** |
| 2 | Topic Preference Agent → Customer | 1 | Reflection with the **default** summary prompt |
| 3 | **Customer** → Engagement Agent | 1 | Reflection with the default prompt |

Notice that in chat 3, the **customer proxy** starts the conversation ("Let's find something fun to read").

> [!TIP]
> `max_turns` controls how much information each step collects. Chat 2 uses one turn to get a quick answer about topics, but you can raise it to ask follow-up questions.

---

## 3. Passing Context Between Chats

The tasks **depend on each other**: the engagement agent needs the name, location, and interests collected earlier.

This is handled by the **summary method**:

1. When a chat ends, its summary is generated (here, `reflection_with_llm` asks the LLM to reflect on the conversation).
2. The summary is **carried over** as context into the following chats.
3. Later agents can use everything collected so far without seeing the full earlier conversations.

The **summary prompt** controls what the summary looks like. In chat 1, it forces a structured JSON object:

```json
{"name": "Alice", "location": "New York"}
```

Structured summaries make the carried-over information **compact and predictable** for the next agent.

---

## 4. Running the Onboarding

```python
from autogen import initiate_chats

chat_results = initiate_chats(chats)
```

`initiate_chats()` runs every chat in the list **in order**. You play the customer, typing a response and pressing Enter whenever you're asked.

### Example Run

| Chat | Agent Asks | Human Answers |
|---|---|---|
| 1 | Name and location? | "Alice", then "New York" |
| 2 | Which topics interest you? | "Dogs" |
| 3 | *(Customer starts: "Let's find something to read")* | Engagement agent replies with dog-related fun content **personalized** with Alice's name and location |

The engagement agent never asked for Alice's details itself. It received them through the **carried-over summaries**.

---

## 5. Inspecting the Results

`initiate_chats()` returns **one `ChatResult` per chat**.

### Summaries

```python
for chat_result in chat_results:
    print(chat_result.summary)
    print("\n")
```

| Chat | Summary |
|---|---|
| 1 | JSON with the customer's name and location |
| 2 | "Alice is interested in reading about dog-related topics." |
| 3 | The engagement message sent to the customer |

### Cost

```python
for chat_result in chat_results:
    print(chat_result.cost)
    print("\n")
```

Each chat reports its own **total cost**, **prompt tokens**, and **completion tokens**.

---

## Key Takeaways

- **Decompose** multi-step tasks into sub-tasks, each handled by a specialized agent.
- **Sequential chats** run a list of two-agent chats in order, using `initiate_chats()`.
- Each chat is defined by a **sender, recipient, kickoff message, `max_turns`, and summary settings**.
- **Summaries carry context** from earlier chats into later ones, which is how dependent tasks share information.
- **`reflection_with_llm`** + a **custom summary prompt** can turn a conversation into structured data (like JSON).
- A **proxy agent** with `human_input_mode="ALWAYS"` and `llm_config=False` puts a **real human in the loop**.
- Either agent can start a chat: the customer proxy starts chat 3.
- `initiate_chats()` returns a **list of `ChatResult`s**, each with its own summary and cost.

**Next lesson:** the **reflection** design pattern with **nested chats**, where a chat (or sequence of chats) runs *inside* another chat as an agent's "inner monologue".
- **`generate_reply()`** is stateless; **conversations** (`initiate_chat`, `send`) maintain state.
- **`initiate_chat()`** starts a conversation; `max_turns` caps its length.
- **`ChatResult`** exposes `chat_history`, `cost` (tokens and dollars), and `summary`.
- **`summary_method="reflection_with_llm"`** produces an LLM-written summary instead of just the last message.
- **`is_termination_msg`** gives flexible, content-based stopping, checked by each agent on the messages it receives.
- **Caching** makes repeated runs with the same input return the same output.
