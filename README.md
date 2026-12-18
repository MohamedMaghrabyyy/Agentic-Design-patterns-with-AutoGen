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

## Multi-Agent Conversation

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

# Sequential Chats and Customer Onboarding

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

# Reflection and Blog Post Writing

## Overview

This lesson uses the **reflection** design pattern to produce a high-quality blog post. It builds up in three stages:

| Stage | Setup | Quality of Feedback |
|---|---|---|
| 1 | A single **writer** agent | None. One-shot output. |
| 2 | **Writer + critic** (simple reflection) | General feedback from one critic |
| 3 | **Writer + critic with nested reviewers** | Specialized feedback (SEO, legal, ethics), aggregated by a meta reviewer |

**The task:**

```python
task = '''
    Write a concise but engaging blogpost about
    DeepLearning.AI. Make sure the blogpost is
    within 100 words.
'''
```

---

## 1. Setup

```python
llm_config = {"model": "gpt-3.5-turbo"}
```

> [!WARNING]
> `gpt-3.5-turbo` has been retired, and calling it now returns a `410 model_retired` error. Replace it with a model your API key can access.

---

## 2. Stage 1: A Single Writer Agent

```python
import autogen

writer = autogen.AssistantAgent(
    name="Writer",
    system_message="You are a writer. You write engaging and concise "
        "blogpost (with title) on given topics. You must polish your "
        "writing based on the feedback you receive and give a refined "
        "version. Only return your final work without additional comments.",
    llm_config=llm_config,
)

reply = writer.generate_reply(messages=[{"content": task, "role": "user"}])
print(reply)
```

- The writer is an LLM-backed `AssistantAgent`.
- Its system message already prepares it for reflection: *"polish your writing based on the feedback you receive"*.
- `generate_reply()` gives a **one-shot** blog post. It's decent, but nothing reviews or improves it.

---

## 3. Stage 2: Simple Reflection with a Critic

**Reflection** means having the work reviewed and then improved based on that review. One way to do this is to add a **second agent** whose job is to critique the first agent's work.

### The Critic Agent

```python
critic = autogen.AssistantAgent(
    name="Critic",
    is_termination_msg=lambda x: x.get("content", "").find("TERMINATE") >= 0,
    llm_config=llm_config,
    system_message="You are a critic. You review the work of "
                "the writer and provide constructive "
                "feedback to help improve the quality of the content.",
)
```

### Running the Reflection Loop

```python
res = critic.initiate_chat(
    recipient=writer,
    message=task,
    max_turns=2,
    summary_method="last_msg"
)
```

**What happens:**

```mermaid
sequenceDiagram
    participant C as Critic
    participant W as Writer
    C->>W: Task (write the blog post)
    W->>C: Draft v1
    C->>W: Feedback
    W->>C: Refined draft v2
```

- The **critic** starts the chat by sending the task to the writer.
- The writer produces a draft, the critic gives feedback, and the writer refines it.
- `max_turns=2` allows two rounds of this exchange.
- `summary_method="last_msg"` makes the final refined blog post the chat's summary.

**Limitation:** the feedback is **general**. One critic with one prompt can't reliably check many specialized aspects, like search ranking, legal risk, and ethics, at the same time.

---

## 4. Stage 3: Reflection with Nested Chats

### What Is a Nested Chat?

A **nested chat** is a chat (or a sequence of chats) that is **registered inside an agent** and runs as that agent's **inner monologue**.

- From the **outside**, the agent looks like it's just replying normally.
- On the **inside**, before replying, it runs a whole hidden conversation with other agents, then uses the outcome as its reply.

> [!NOTE]
> **Analogy:** You manage a team of agents. Nested chat means one of the agents you manage **has its own team**. When you hand it work, it quietly consults its team and then reports back with one combined answer.

In this lesson, the critic doesn't write feedback itself anymore. It **delegates the review to a panel of specialist reviewers** and returns their combined verdict.

### A. Creating the Specialist Reviewers

```python
SEO_reviewer = autogen.AssistantAgent(
    name="SEO Reviewer",
    llm_config=llm_config,
    system_message="You are an SEO reviewer, known for "
        "your ability to optimize content for search engines, "
        "ensuring that it ranks well and attracts organic traffic. "
        "Make sure your suggestion is concise (within 3 bullet points), "
        "concrete and to the point. "
        "Begin the review by stating your role.",
)

legal_reviewer = autogen.AssistantAgent(
    name="Legal Reviewer",
    llm_config=llm_config,
    system_message="You are a legal reviewer, known for "
        "your ability to ensure that content is legally compliant "
        "and free from any potential legal issues. "
        "Make sure your suggestion is concise (within 3 bullet points), "
        "concrete and to the point. "
        "Begin the review by stating your role.",
)

ethics_reviewer = autogen.AssistantAgent(
    name="Ethics Reviewer",
    llm_config=llm_config,
    system_message="You are an ethics reviewer, known for "
        "your ability to ensure that content is ethically sound "
        "and free from any potential ethical issues. "
        "Make sure your suggestion is concise (within 3 bullet points), "
        "concrete and to the point. "
        "Begin the review by stating your role. ",
)

meta_reviewer = autogen.AssistantAgent(
    name="Meta Reviewer",
    llm_config=llm_config,
    system_message="You are a meta reviewer, you aggragate and review "
    "the work of other reviewers and give a final suggestion on the content.",
)
```

| Reviewer | Focus |
|---|---|
| **SEO** | Search ranking and organic traffic |
| **Legal** | Legal compliance and potential legal issues |
| **Ethics** | Ethical soundness |
| **Meta** | Aggregates all reviews into a final suggestion |

The three specialist prompts share two design choices:

- **"Concise (within 3 bullet points), concrete and to the point"** keeps the feedback actionable.
- **"Begin the review by stating your role"** makes it clear which reviewer said what when the reviews are aggregated.

The **meta reviewer** mimics a real review process, like a lead editor or an area chair, combining everyone's input into one decision.

### B. Getting the Content to the Reviewers

The reviewers need to see the writer's latest draft. Instead of a fixed string, the kickoff message is a **function** that builds the message at runtime:

```python
def reflection_message(recipient, messages, sender, config):
    return f'''Review the following content. 
            \n\n {recipient.chat_messages_for_summary(sender)[-1]['content']}'''
```

- `recipient` is the critic (the agent that received the writer's message).
- `sender` is the writer.
- `chat_messages_for_summary(sender)[-1]` gets the **latest message from the writer** in the outer chat, which is the current draft.

This is the bridge between the **outer chat** (writer ↔ critic) and the **inner chat** (critic ↔ reviewers).

### C. Defining the Nested Review Chats

The nested chat is itself a **sequential chat** (from Lesson 2):

```python
review_chats = [
    {
        "recipient": SEO_reviewer,
        "message": reflection_message,
        "summary_method": "reflection_with_llm",
        "summary_args": {"summary_prompt":
            "Return review into as JSON object only:"
            "{'Reviewer': '', 'Review': ''}. Here Reviewer should be your role",},
        "max_turns": 1
    },
    {
        "recipient": legal_reviewer,
        "message": reflection_message,
        "summary_method": "reflection_with_llm",
        "summary_args": {"summary_prompt":
            "Return review into as JSON object only:"
            "{'Reviewer': '', 'Review': ''}.",},
        "max_turns": 1
    },
    {
        "recipient": ethics_reviewer,
        "message": reflection_message,
        "summary_method": "reflection_with_llm",
        "summary_args": {"summary_prompt":
            "Return review into as JSON object only:"
            "{'reviewer': '', 'review': ''}",},
        "max_turns": 1
    },
    {
        "recipient": meta_reviewer,
        "message": "Aggregrate feedback from all reviewers and give final suggestions on the writing.",
        "max_turns": 1
    },
]
```

| Detail | Why |
|---|---|
| **No `sender` key** | The critic is the sender by default, because the chats are registered on it. |
| **`max_turns: 1`** | Each reviewer gives one review; no back-and-forth needed. |
| **`reflection_with_llm` + JSON summary prompt** | Each review is condensed into a structured `{Reviewer, Review}` object. |
| **Summaries carry over** | Like any sequential chat, earlier summaries are passed on as context, so the meta reviewer sees all three JSON reviews. |
| **Meta reviewer has a plain-string message** | It doesn't need the draft directly, just the carried-over reviews to aggregate. |

### D. Registering the Nested Chat on the Critic

```python
critic.register_nested_chats(
    review_chats,
    trigger=writer,
)
```

- `register_nested_chats()` attaches the review chats to the critic as its **inner monologue**.
- **`trigger=writer`** means that **whenever the critic receives a message from the writer**, it automatically runs the nested chats instead of replying directly.
- The nested chat's final result (the meta reviewer's aggregated suggestion) becomes the **critic's reply** to the writer.

### E. Running It

```python
res = critic.initiate_chat(
    recipient=writer,
    message=task,
    max_turns=2,
    summary_method="last_msg"
)

print(res.summary)
```

The outer call is **exactly the same as in Stage 2**. The only difference is the nested chat registered on the critic.

**What happens:**

```mermaid
sequenceDiagram
    participant W as Writer
    participant C as Critic
    participant S as SEO Reviewer
    participant L as Legal Reviewer
    participant E as Ethics Reviewer
    participant M as Meta Reviewer

    C->>W: Task
    W->>C: Draft v1
    Note over C: Message from writer triggers the nested chat
    C->>S: Review the following content...
    S-->>C: JSON review (e.g. add keywords: "AI courses", "Andrew Ng")
    C->>L: Review the following content...
    L-->>C: JSON review (e.g. check the title for legal issues)
    C->>E: Review the following content...
    E-->>C: JSON review (e.g. no ethical concerns)
    C->>M: Aggregate feedback from all reviewers
    M-->>C: Final aggregated suggestions
    C->>W: Aggregated feedback (as the critic's reply)
    W->>C: Refined draft v2
```

`res.summary` returns the **final refined blog post**.

---

## 5. Simple Reflection vs. Nested Chat Reflection

| | Simple Reflection | Nested Chat Reflection |
|---|---|---|
| **Who gives feedback** | The critic, directly | A panel of specialists, behind the critic |
| **Feedback quality** | General | Specialized and structured (SEO, legal, ethics) |
| **Agents involved** | 2 | 6 (writer, critic, 3 reviewers, meta reviewer) |
| **Critic's role** | Writes the review itself | **Orchestrates** the review and relays the result |
| **What the writer sees** | Critic's feedback | One aggregated review, also from the critic |
| **Outer code** | `critic.initiate_chat(writer, ...)` | **Same call**, plus `register_nested_chats` on the critic |
| **Cost** | Lower: fewer LLM calls | Higher: one call per reviewer plus summaries |

The key insight is in the last two rows: **the writer's side doesn't change at all.** The writer still talks to a single critic. All the extra complexity is **hidden inside the critic**.

---

## 6. The General Idea of Nested Chats

Nested chats let you **package a complex multi-agent workflow behind a single agent**.

**Why use them:**

- **Encapsulation:** Complex internal workflows (multiple reviewers, tools, sub-tasks) are hidden behind one agent's interface. Other agents just send it a message and get a reply.
- **Modularity:** You can upgrade an agent's "thinking" (for example, simple critic → review panel) **without changing** the rest of the system or the outer conversation.
- **Specialization:** Instead of one prompt doing everything, each sub-agent focuses on one aspect, which usually gives better and more concrete results.
- **Hierarchy:** Agents can manage their own agents, which can manage theirs, creating layered team structures.
- **Automatic activation:** The `trigger` decides *when* the inner monologue runs (for example, only for messages from a specific agent).

**General recipe:**

1. Create the **inner agents** (specialists).
2. Define the **inner chats** as a list, like a sequential chat.
3. Use a **message function** to pass the relevant content from the outer chat to the inner chats.
4. Use **summaries** to condense each inner chat's result.
5. **Register** the inner chats on the outer agent with `register_nested_chats(..., trigger=...)`.
6. Run the outer conversation as usual.

**When to use them:** when a single agent's reply would benefit from **multiple perspectives, multiple steps, or tool use**, but you want the rest of the system to treat it as one simple agent.

---

## Key Takeaways

- **Reflection** improves output by having work reviewed and then refined.
- **Simple reflection** pairs a writer with a critic in a back-and-forth chat. It's easy, but the feedback is general.
- A **nested chat** is a chat (or sequence of chats) registered as an agent's **inner monologue**, run automatically before it replies.
- **`register_nested_chats(chats, trigger=agent)`** runs the inner chats whenever the agent receives a message from `trigger`.
- A **message function** (`reflection_message`) passes the outer chat's latest content into the inner chats.
- **JSON summary prompts** make each reviewer's output structured and easy to aggregate.
- A **meta reviewer** combines the specialist reviews into one final suggestion.
- The **outer conversation stays the same**. Nested chats add depth without changing the interface.

**Next lesson:** combining **tool use** with nested chats in a conversational chess game.

# Tool Use and Conversational Chess

## Overview

This lesson adds **tool use** to agents and combines it with **nested chats** (from Lesson 3). Two LLM agents play chess against each other, and both can **call tools** to see the legal moves and make moves on a real chessboard.

| Agent | Role | Uses LLM? |
|---|---|---|
| **Player White** | Chooses white's moves, **proposes** tool calls | ✅ |
| **Player Black** | Chooses black's moves, **proposes** tool calls | ✅ |
| **Board Proxy** | **Executes** the tools, keeps the board in sync, and keeps asking until a move is made | ❌ |

```python
llm_config = {"model": "gpt-4-turbo"}
```

The course uses GPT-4 Turbo because it plays chess much better than GPT-3.5.

> [!WARNING]
> If this model is retired for your key (like `gpt-3.5-turbo` in Lesson 3), switch to a model that supports tool calling and that you can access.

---

## 1. Setting Up the Board

```python
import chess
import chess.svg
from typing_extensions import Annotated

board = chess.Board()
made_move = False
```

- `chess` (the `python-chess` library) handles the board, the rules, and legal move generation.
- `board` holds the **real game state**.
- `made_move` is a **flag** that tracks whether a move was made. It's used later to decide when the board proxy should stop talking.

---

## 2. Defining the Tools

Tools are **normal Python functions**. The important part is the **type hints with `Annotated`**, which describe each input and output to the LLM.

### Tool 1: `get_legal_moves`

```python
def get_legal_moves() -> Annotated[str, "A list of legal moves in UCI format"]:
    return "Possible moves are: " + ",".join(
        [str(move) for move in board.legal_moves]
    )
```

- Returns every legal move as a string, e.g. `"Possible moves are: e2e4,d2d4,g1f3,..."`.
- **UCI format** writes a move as `from-square + to-square` (e.g. `e2e4` = move the piece on e2 to e4), which is easy for an LLM to read and produce.
- The `Annotated[str, "..."]` description tells the agent **what the result means**.

### Tool 2: `make_move`

```python
def make_move(
    move: Annotated[str, "A move in UCI format."]
) -> Annotated[str, "Result of the move."]:
    move = chess.Move.from_uci(move)
    board.push_uci(str(move))

    global made_move
    made_move = True

    # Show the board with the move highlighted
    display(
        chess.svg.board(
            board,
            arrows=[(move.from_square, move.to_square)],
            fill={move.from_square: "gray"},
            size=200
        )
    )

    # Describe the move in plain words
    piece = board.piece_at(move.to_square)
    piece_symbol = piece.unicode_symbol()
    piece_name = (
        chess.piece_name(piece.piece_type).capitalize()
        if piece_symbol.isupper()
        else chess.piece_name(piece.piece_type)
    )
    return f"Moved {piece_name} ({piece_symbol}) from "\
           f"{chess.SQUARE_NAMES[move.from_square]} to "\
           f"{chess.SQUARE_NAMES[move.to_square]}."
```

Step by step:

1. **Parse** the UCI string into a move object.
2. **Push** it onto the board, which actually plays the move.
3. **Set `made_move = True`** (`global` is needed to change the variable outside the function).
4. **Display** the updated board as an SVG.
5. **Return** a readable result, like `"Moved pawn (♙) from e2 to e4."`, so the agent knows what happened.

> [!NOTE]
> The **docstring-like descriptions in `Annotated`** become the tool's schema. That's how the LLM knows `move` must be a UCI string and what each tool returns.

---

## 3. Creating the Agents

### The Players

```python
from autogen import ConversableAgent

player_white = ConversableAgent(
    name="Player White",
    system_message="You are a chess player and you play as white. "
    "First call get_legal_moves(), to get a list of legal moves. "
    "Then call make_move(move) to make a move.",
    llm_config=llm_config,
)

player_black = ConversableAgent(
    name="Player Black",
    system_message="You are a chess player and you play as black. "
    "First call get_legal_moves(), to get a list of legal moves. "
    "Then call make_move(move) to make a move.",
    llm_config=llm_config,
)
```

The two players are identical apart from their name and color. The system message tells them the **procedure**: check the legal moves first, then move.

> [!IMPORTANT]
> Mentioning the tools in the system message is **not enough**. The agents still need the actual tool definitions, which come from **registering** the tools (section 4).

### The Board Proxy

```python
def check_made_move(msg):
    global made_move
    if made_move:
        made_move = False
        return True
    else:
        return False

board_proxy = ConversableAgent(
    name="Board Proxy",
    llm_config=False,
    is_termination_msg=check_made_move,
    default_auto_reply="Please make a move.",
    human_input_mode="NEVER",
)
```

| Setting | Effect |
|---|---|
| `llm_config=False` | No LLM. This agent doesn't think. |
| `is_termination_msg=check_made_move` | Stops the conversation **once a move has been made** |
| `default_auto_reply="Please make a move."` | Its only reply when it isn't running a tool |
| `human_input_mode="NEVER"` | Fully automatic |

`check_made_move` also **resets** the flag to `False`, so the next turn starts clean.

**The board proxy's job:**

- **Executes** the tool calls the players propose.
- **Keeps pushing** ("Please make a move.") until a move is actually made.
- Makes sure moves are only made through the tools, so they're **legal** and the board stays in sync.

---

## 4. Registering the Tools

```python
from autogen import register_function

for caller in [player_white, player_black]:
    register_function(
        get_legal_moves,
        caller=caller,
        executor=board_proxy,
        name="get_legal_moves",
        description="Get legal moves.",
    )

    register_function(
        make_move,
        caller=caller,
        executor=board_proxy,
        name="make_move",
        description="Call this tool to make a move.",
    )
```

### Caller vs. Executor

This is the core idea of tool use in AutoGen. **Proposing** a tool call and **running** it are done by **different agents**:

| Role | Agent | What It Does |
|---|---|---|
| **Caller** | A player | Its LLM **decides** to call a tool and with which arguments |
| **Executor** | Board proxy | **Runs** the actual Python function and returns the result |

```mermaid
sequenceDiagram
    participant P as Player (caller)
    participant B as Board Proxy (executor)
    P->>B: Tool call: get_legal_moves()
    B->>P: "Possible moves are: e2e4, d2d4, ..."
    P->>B: Tool call: make_move("e2e4")
    B->>P: "Moved pawn from e2 to e4."
```

### What `register_function` Does for You

```python
player_black.llm_config["tools"]
```

Inspecting this shows a tool list in **OpenAI's tool-calling format**, with `type`, `name`, `description`, and `parameters` **filled in automatically** from your function and its `Annotated` hints.

> [!TIP]
> You don't write any JSON schemas by hand. Write a normal Python function with good annotations, register it, and AutoGen generates the schema.

---

## 5. Hiding Tool Use Inside Nested Chats

The players should **talk to each other** about the game, but each player needs to **work with the board** (check the moves, make a move) before replying. Nested chats keep that board work out of the main conversation.

```python
player_white.register_nested_chats(
    trigger=player_black,
    chat_queue=[
        {
            "sender": board_proxy,
            "recipient": player_white,
            "summary_method": "last_msg",
        }
    ],
)

player_black.register_nested_chats(
    trigger=player_white,
    chat_queue=[
        {
            "sender": board_proxy,
            "recipient": player_black,
            "summary_method": "last_msg",
        }
    ],
)
```

| Setting | Meaning |
|---|---|
| `trigger=player_black` | When White receives a message **from Black**, run the nested chat first |
| `chat_queue` | Just **one** inner chat: board proxy ↔ that player |
| `"sender": board_proxy` | The board proxy starts the inner chat |
| `"summary_method": "last_msg"` | The inner chat's last message becomes the player's reply to the opponent |

There's no `"message"` key, so the inner chat starts with the **opponent's last message** (e.g. "I moved my knight to f6, your turn") forwarded by the board proxy.

### Comparison with Lesson 3

| | Lesson 3 (Blog Post) | Lesson 4 (Chess) |
|---|---|---|
| Agent with the nested chat | Critic | Each player |
| Trigger | Message from the writer | Message from the opponent |
| Inner chat(s) | 4 reviewers in sequence | 1 chat with the board proxy |
| Purpose of the inner chat | Get specialist feedback | **Use tools** to make a legal move |
| What the outer agent sees | Aggregated feedback | A message describing the move |

---

## 6. Playing the Game

```python
board = chess.Board()

chat_result = player_black.initiate_chat(
    player_white,
    message="Let's play chess! Your move.",
    max_turns=2,
)
```

### What Happens on One Turn

```mermaid
sequenceDiagram
    participant Bk as Player Black
    participant W as Player White
    participant B as Board Proxy

    Bk->>W: "Let's play chess! Your move."
    Note over W: Message from Black triggers White's nested chat
    B->>W: (forwards Black's message)
    W->>B: get_legal_moves()
    B->>W: "Possible moves are: e2e4, d2d4, ..."
    W->>B: make_move("e2e4")
    B->>W: "Moved pawn from e2 to e4."
    W->>B: "I moved my pawn to e4. Your turn."
    Note over B: made_move = True → board proxy stops
    W->>Bk: "I moved my pawn to e4. Your turn."
    Note over Bk: Message from White triggers Black's nested chat
```

**Example run (`max_turns=2`):**

1. Black: *"Let's play chess! Your move."*
2. **White's nested chat** → `get_legal_moves` → `make_move("e2e4")` → *"Moved the pawn from e2 to e4."*
3. White → Black: announces its move.
4. **Black's nested chat** → `get_legal_moves` → `make_move("g8f6")` → *"Moved the knight from g8 to f6."*
5. Black → White: *"I've moved my knight from g8 to f6. It's your turn."*
6. White repeats the pattern and moves a knight. Then two turns are done.

---

## 7. Making It More Fun: Chit-Chat

So far the players only announce their moves. To make the game livelier, add one instruction to each system message:

```python
player_white = ConversableAgent(
    name="Player White",
    system_message="You are a chess player and you play as white. "
    "First call get_legal_moves(), to get a list of legal moves. "
    "Then call make_move(move) to make a move. "
    "After a move is made, chitchat to make the game fun.",
    llm_config=llm_config,
)
# same change for player_black
```

> [!NOTE]
> Re-creating the agents means you must **re-register the tools and nested chats** too. They belong to the old agent objects.

### Hiding the Inner Chat with `silent`

```python
player_white.register_nested_chats(
    trigger=player_black,
    chat_queue=[
        {
            "sender": board_proxy,
            "recipient": player_white,
            "summary_method": "last_msg",
            "silent": True,
        }
    ],
)
```

`"silent": True` hides the inner tool-calling conversation, so you only see the **outer conversation** between the two players.

**Result:** the players banter while playing:

- White: *"…Let's see how you respond to this classic opening."*
- Black: *"I moved my pawn to c5, opting for the Sicilian Defense… What strategy are you planning next?"*
- White: *"I just moved my pawn to d4… The center is heating up!"*

---

## 8. The General Pattern

Tool use in AutoGen always needs **two roles**:

1. An agent that can **propose** tool calls (has an LLM + the tool schema).
2. An agent that can **execute** tool calls (has the actual function).

You can arrange them in two ways:

| Approach | How | Effect |
|---|---|---|
| **Hidden** (this lesson) | Put the proposer ↔ executor exchange inside a **nested chat** | From outside, it looks like **one agent** that can use tools |
| **Explicit** | Let the proposer and executor talk openly | The separation between proposing and executing is visible |

Next lesson covers other ways to use tools: having agents **write and execute free-form code**, and use user-defined functions in code.

---

## Key Takeaways

- **Tools are plain Python functions**. `Annotated` type hints describe inputs and outputs to the LLM.
- **`register_function(func, caller=..., executor=...)`** makes a tool available and generates the OpenAI-style schema automatically.
- **Caller vs. executor:** the caller's LLM *proposes* the tool call, and the executor *runs* it.
- Describing tools in the system message tells the agent *when/how* to use them, but **registration** is what makes them work.
- The **board proxy** has no LLM. It executes tools, nudges with a default reply, and stops via `is_termination_msg` once a move is made.
- A **global flag** (`made_move`) connects tool execution to the termination check.
- **Nested chats hide tool use**, so each player looks like a single agent that "just makes a move".
- **`"silent": True`** hides the inner conversation from the output.
- Changing an agent means **re-registering** its tools and nested chats.

# Lessons 5–6: Coding and Planning (New Concepts Only)

## Lesson 5: Coding and Financial Analysis

### Why Code Instead of Tools?

Tool calling (Lesson 4) needs a model that supports function calling, and it limits the agent to predefined functions. **Code execution** lets the agent write **free-form code** for anything, and it works with **any LLM**.

### Code Executor

```python
from autogen.coding import LocalCommandLineCodeExecutor

executor = LocalCommandLineCodeExecutor(
    timeout=60,
    work_dir="coding",
)
```

- Runs code locally. Alternatives include **Docker** and **Jupyter** executors.
- Generated code and output files go into `work_dir`.

### The Two-Agent Coding Setup

```python
code_executor_agent = ConversableAgent(
    name="code_executor_agent",
    llm_config=False,
    code_execution_config={"executor": executor},
    human_input_mode="ALWAYS",
    default_auto_reply="Please continue. If everything is done, reply 'TERMINATE'.",
)

code_writer_agent = AssistantAgent(
    name="code_writer_agent",
    llm_config=llm_config,
    code_execution_config=False,
    human_input_mode="NEVER",
)
```

| Agent | Role |
|---|---|
| **Code writer** (`AssistantAgent`) | Proposes code. Its **default system message** is already a detailed coding prompt: plan first, write complete code in code blocks, fix errors from the output, reply `TERMINATE` when done. |
| **Code executor** | No LLM. Runs the code and asks a **human to approve** first (`ALWAYS`): press Enter to run, or type feedback to change the code. |

**Flow:** the writer proposes a plan and code (e.g. `yfinance` + `matplotlib` for an NVDA/TSLA YTD plot), the executor runs it, the writer checks the result, and the loop ends with `TERMINATE`.

### User-Defined Functions in Code

You can give the agent your own functions to **import and use in its code**:

```python
executor = LocalCommandLineCodeExecutor(
    timeout=60,
    work_dir="coding",
    functions=[get_stock_prices, plot_stock_prices],
)

code_writer_agent_system_message += executor.format_functions_for_prompt()
```

- `functions=[...]`: AutoGen puts them in an auto-generated `functions` module, so the agent can write `from functions import get_stock_prices`.
- `format_functions_for_prompt()`: adds the functions' **signatures and docstrings** to the writer's system message, so write good docstrings.
- **Result:** shorter, cleaner code that reuses your trusted logic.

### Small Details

- A `# filename: xyz.py` line in a code block **saves the code to that file**. Without it, the code is deleted after it runs.

### Tool Calling vs. Code Execution

| | Tool Calling | Code Execution |
|---|---|---|
| Model requirement | Needs function-calling support | Any LLM |
| Flexibility | Only the predefined functions | Any code the agent can write |
| Predictability | More **deterministic** and safer | Less predictable |
| Use user functions? | Yes (registered tools) | Yes (via `functions=[...]`) |

---

## Planning and Group Chat

### Group Chat

Sequential chat makes **you** design every step and pick the agent for it. In a **group chat**, you just define agents with roles, put them together, and a **manager LLM** decides who speaks next.

```python
groupchat = autogen.GroupChat(
    agents=[user_proxy, engineer, writer, executor, planner],
    messages=[],
    max_round=10,
)

manager = autogen.GroupChatManager(
    groupchat=groupchat,
    llm_config=llm_config,
)

user_proxy.initiate_chat(manager, message=task)
```

**How it works:**

1. Every message is **broadcast** to all agents, so they all share the full history.
2. The **manager** picks the next speaker using the conversation so far and each agent's **description**.
3. This repeats until `max_round` is reached.

### The Agents

| Agent | Role |
|---|---|
| **Admin** (user proxy) | Sends the task and gives feedback. `ALWAYS` asks a human; if the human skips, it replies with its LLM. |
| **Planner** | Breaks the task into steps, checks progress after each step, and works around failures. |
| **Engineer** (`AssistantAgent`) | Writes code based on the plan. |
| **Executor** | Runs the code. `last_n_messages=3` makes it look back through recent messages for code to run. |
| **Writer** | Writes the blog post in markdown and refines it based on feedback. |

### `description` vs. `system_message`

| | `system_message` | `description` |
|---|---|---|
| **Audience** | The agent itself | **Other agents** (mainly the manager) |
| **Purpose** | Detailed instructions | Short summary of the role, used to decide **when to pick this agent** |

### Planning Pattern

The **planner agent** provides task decomposition. It suggests an initial plan, then reviews progress after each step and directs what comes next.

**Problem:** the LLM manager doesn't always follow the plan. In the demo, the writer jumped in and **skipped a step**.

### Controlling Speaker Order

```python
groupchat = autogen.GroupChat(
    agents=[user_proxy, engineer, writer, executor, planner],
    messages=[],
    max_round=10,
    allowed_or_disallowed_speaker_transitions={
        user_proxy: [engineer, writer, executor, planner],
        engineer: [user_proxy, executor],
        writer: [user_proxy, planner],
        executor: [user_proxy, engineer, planner],
        planner: [user_proxy, engineer, writer],
    },
    speaker_transitions_type="allowed",
)
```

- For each agent, you list **who may speak after it**. Use `"allowed"` for a whitelist or `"disallowed"` for a blacklist.
- Here, the writer can't speak right after the executor, so the **planner gets to review progress** before writing starts.
- This works like a **finite state machine**: the order is constrained but still flexible, which sits between sequential chat and a fully free group chat.

**Other ways to control speaker order:** add natural-language transition hints to the descriptions, or define the exact order in code (covered in the AutoGen docs).

### Sequential Chat vs. Group Chat

| | Sequential Chat | Group Chat |
|---|---|---|
| Who designs the steps | Developer | Agents (planner + manager) |
| Speaker order | Fixed | Chosen by the LLM manager (optionally constrained) |
| Flexibility | Low | High: agents can go back and forth and chime in |
| Predictability | High | Lower |
