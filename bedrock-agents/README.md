# Amazon Bedrock Agents – Learning Plan

## What is Amazon Bedrock Agents?

Amazon Bedrock Agents lets you build **autonomous AI agents** that understand user requests, break them into steps, call APIs (action groups), query knowledge bases (RAG), and return results — all orchestrated by a foundation model.

You don't provision capacity, manage infrastructure, or write custom orchestration code. Amazon Bedrock handles prompt engineering, memory, monitoring, encryption, user permissions, and API invocation.

---

## Architecture

```
User Input
    ↓
┌─────────────────────────────────────────────────┐
│            Bedrock Agent Runtime                  │
│                                                   │
│  1. PRE-PROCESSING                               │
│     Validate & categorize user input              │
│                                                   │
│  2. ORCHESTRATION (loops until complete)           │
│     ┌──────────────────────────────────────┐      │
│     │  FM interprets → generates rationale  │     │
│     │  Predicts action or KB query          │     │
│     │         ↓              ↓              │     │
│     │  ┌──────────┐  ┌─────────────┐       │     │
│     │  │  Action   │  │ Knowledge   │       │     │
│     │  │  Groups   │  │   Bases     │       │     │
│     │  │ (Lambda / │  │   (RAG)     │       │     │
│     │  │  Return   │  │             │       │     │
│     │  │  Control) │  │             │       │     │
│     │  └──────────┘  └─────────────┘       │     │
│     │         ↓                             │     │
│     │    Observation → re-evaluate          │     │
│     └──────────────────────────────────────┘     │
│                                                   │
│  3. POST-PROCESSING (optional)                   │
│     Format final response                         │
└───────────────────────────────────────────────────┘
    ↓
Agent Response
```

---

## Key Concepts

| Concept | Description |
|---|---|
| **Agent** | Autonomous orchestrator powered by a foundation model |
| **Action Groups** | APIs/functions the agent can call (OpenAPI schema + Lambda or return control) |
| **Knowledge Bases** | Data sources the agent can query for context (RAG) |
| **Instructions** | Natural language description of what the agent should do |
| **Orchestration** | The loop where the FM reasons, acts, observes, and repeats |
| **Traces** | Step-by-step visibility into the agent's reasoning |
| **Aliases & Versions** | Deployment management (like Lambda aliases) |
| **Sessions** | Conversation context maintained across multiple invocations |

---

## Key APIs

### Build-time
- `CreateAgent` – Create a new agent with FM and instructions
- `CreateAgentActionGroup` – Define actions the agent can perform
- `AssociateAgentKnowledgeBase` – Connect a knowledge base
- `PrepareAgent` – Package the agent for testing
- `CreateAgentAlias` – Create an alias pointing to a version

### Runtime
- `InvokeAgent` – Start the full orchestration loop with user input

---

## Learning Path

| # | File | Topic |
|---|---|---|
| 1 | `01_create_lambda.py` | Create a Lambda function as the agent's action handler |
| 2 | `02_create_agent.py` | Create and configure a Bedrock Agent |
| 3 | `03_add_action_group.py` | Define action groups with OpenAPI schema |
| 4 | `04_invoke_agent.py` | Invoke the agent and process streaming responses |
| 5 | `05_knowledge_base.py` | Create and associate a knowledge base (RAG) |
| 6 | `06_cleanup.py` | Clean up all created resources |

---

## Prerequisites

```bash
pip install -r requirements.txt
```

- AWS account with Bedrock access
- IAM role with `bedrock:*` and `lambda:*` permissions
- Model access enabled for your chosen FM
- AWS credentials configured (`aws configure`)

---

## Agent Workflow Step by Step

1. **Create a Lambda function** – Handles the actual API logic when the agent decides to act
2. **Create the agent** – Choose a foundation model, write instructions
3. **Add action groups** – Define what the agent can do (OpenAPI schema → Lambda)
4. **Prepare the agent** – Package all components for testing
5. **Test with `TSTALIASID`** – Use the test alias in the console or via SDK
6. **Deploy with alias** – Create a version and alias for production
7. **Invoke from your application** – Call `InvokeAgent` via SDK

---

## Useful Links

- [Bedrock Agents Documentation](https://docs.aws.amazon.com/bedrock/latest/userguide/agents.html)
- [How Agents Work](https://docs.aws.amazon.com/bedrock/latest/userguide/agents-how.html)
- [Agent Tutorial](https://docs.aws.amazon.com/bedrock/latest/userguide/agent-tutorial.html)
- [Agent SDK Examples (Python)](https://docs.aws.amazon.com/code-library/latest/ug/python_3_bedrock-agent_code_examples.html)
- [AWS Bedrock Samples (GitHub)](https://github.com/aws-samples/amazon-bedrock-samples/tree/main/agents-and-function-calling)
