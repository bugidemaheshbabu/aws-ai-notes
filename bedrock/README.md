# Amazon Bedrock for Beginners – From First Prompt to AI Agent

> **Source:** [YouTube - AWS Developers](https://www.youtube.com/watch?v=FAgmR9VV0GQ)
> **Channel:** AWS Developers
> **Title:** Amazon Bedrock for Beginners – From First Prompt to AI Agent (Full Tutorial)

---

## What is Amazon Bedrock?

Amazon Bedrock is a **fully managed AWS service** that provides secure, enterprise-grade access to **100+ foundation models (FMs)** from leading AI companies (Amazon, Anthropic, Meta, Mistral AI, Cohere, AI21 Labs, Stability AI, and more). It enables you to build and scale generative AI applications without managing infrastructure.

### Key Capabilities

| Capability | Description |
|---|---|
| **Model Access** | Access 100+ foundation models from multiple providers through a single API |
| **Inference APIs** | Multiple API options: Converse API, Invoke API, Messages API, Chat Completions API, Responses API |
| **Knowledge Bases** | Build RAG (Retrieval-Augmented Generation) applications with your own data |
| **Agents** | Create autonomous AI agents that can take actions and call APIs |
| **Guardrails** | Apply safety filters and content policies to model inputs/outputs |
| **Fine-tuning** | Customize models with your own data for better performance |
| **Prompt Management** | Manage and version prompt templates |

---

## Tutorial Breakdown

### 1. Setting Up Your Environment

#### Step 1: AWS Account
- Sign up for an [AWS Account](https://portal.aws.amazon.com/billing/signup) if you don't have one
- Navigate to the Amazon Bedrock console

#### Step 2: API Key / Credentials
- **Quick start:** Generate a short-term API key from the [Bedrock Console](https://console.aws.amazon.com/bedrock/home#/api-keys/short-term/create)
- **Production:** Use IAM roles or temporary credentials (recommended)

#### Step 3: Enable Model Access
- Open the AWS IAM Console
- Attach the `bedrock:*` permissions to your IAM user/role:

```json
{
    "Version": "2012-10-17",
    "Statement": [
        {
            "Sid": "BedrockFullAccess",
            "Effect": "Allow",
            "Action": ["bedrock:*"],
            "Resource": "*"
        }
    ]
}
```

#### Step 4: Install the SDK

```bash
pip install boto3 anthropic
```

#### Step 5: Set Environment Variables

```bash
# For Anthropic Messages API
export ANTHROPIC_API_KEY="<your-bedrock-api-key>"
export ANTHROPIC_BASE_URL="https://bedrock-mantle.<your-region>.api.aws/anthropic"

# For boto3 (AWS SDK)
export AWS_ACCESS_KEY_ID="<your-access-key>"
export AWS_SECRET_ACCESS_KEY="<your-secret-key>"
export AWS_DEFAULT_REGION="us-east-1"
```

---

### 2. Your First Prompt (Basic Inference)

The simplest way to get started – send a single prompt to a model and get a response.

**File:** `01_first_prompt.py`

Uses the Anthropic Messages API to send a basic request to Claude on Bedrock.

```python
import anthropic

client = anthropic.Anthropic()

response = client.messages.create(
    model="anthropic.claude-sonnet-4-20250514",
    max_tokens=1024,
    messages=[{"role": "user", "content": "Can you explain the features of Amazon Bedrock?"}]
)
print(response)
```

---

### 3. Using the Converse API (Recommended)

The **Converse API** is the recommended way to interact with Bedrock models. It provides a **consistent, model-agnostic interface** – write code once and use it with any supported model.

**File:** `02_converse_api.py`

Key concepts:
- **`messages`** – Array of user/assistant messages for conversation context
- **`system`** – System prompts to set persona/behavior
- **`inferenceConfig`** – Common parameters (temperature, maxTokens, topP)
- **`additionalModelRequestFields`** – Model-specific parameters

```python
response = bedrock_client.converse(
    modelId=model_id,
    messages=messages,
    system=system_prompts,
    inferenceConfig={"temperature": 0.5},
    additionalModelRequestFields={"top_k": 200}
)
```

#### Converse API Response Structure

```json
{
    "output": {
        "message": {
            "role": "assistant",
            "content": [{"text": "Response text here..."}]
        }
    },
    "stopReason": "end_turn",
    "usage": {
        "inputTokens": 125,
        "outputTokens": 60,
        "totalTokens": 185
    },
    "metrics": {
        "latencyMs": 1175
    }
}
```

---

### 4. Streaming Responses

For real-time output, use **ConverseStream** to stream tokens as they are generated.

**File:** `03_streaming.py`

Stream events arrive in this order:
```
messageStart → contentBlockStart → contentBlockDelta (repeated) → contentBlockStop → messageStop → metadata
```

---

### 5. Multi-Turn Conversations

Maintain conversation context by including **all previous messages** in subsequent requests.

**File:** `04_multi_turn_conversation.py`

The pattern:
1. Send user message → get assistant response
2. Append both to the messages array
3. Send next user message with full history → get next response
4. Repeat

---

### 6. Tool Use / Function Calling

Models can use **tools** (functions you define) to perform actions like looking up data, calling APIs, or performing calculations.

**File:** `05_tool_use.py`

How it works:
1. Define tools with name, description, and input schema
2. Send a user message with tool definitions
3. Model decides if/which tool to call and provides arguments
4. Your code executes the tool and returns results
5. Model uses the tool result to generate a final response

```
User Message → Model (decides to use tool) → Your Code (executes tool) → Model (generates final answer)
```

---

### 7. Guardrails

**Amazon Bedrock Guardrails** let you apply safety filters and content policies to model inputs and outputs.

**File:** `06_guardrails.py`

Guardrail capabilities:
- **Content filters** – Block harmful content (hate, violence, sexual, etc.)
- **Denied topics** – Prevent discussion of specific topics
- **Word filters** – Block specific words or phrases
- **PII detection** – Detect and redact personally identifiable information
- **Contextual grounding** – Check responses against source material

---

### 8. Building an AI Agent

The culmination of the tutorial – building an **autonomous AI agent** that can:
- Understand user requests and break them into steps
- Collect additional information through natural conversation
- Take actions by calling APIs (action groups)
- Query knowledge bases for data augmentation

**File:** `07_ai_agent.py`

#### Agent Architecture

```
User Input
    ↓
┌─────────────────────────────┐
│     Amazon Bedrock Agent     │
│                             │
│  ┌─────────────────────┐    │
│  │  Foundation Model    │    │
│  │  (Orchestration)     │    │
│  └──────┬──────────┬───┘    │
│         │          │         │
│    ┌────▼────┐ ┌──▼──────┐  │
│    │ Action  │ │Knowledge│  │
│    │ Groups  │ │  Bases  │  │
│    │ (APIs)  │ │ (RAG)   │  │
│    └─────────┘ └─────────┘  │
└─────────────────────────────┘
    ↓
Agent Response
```

#### Steps to Build an Agent:
1. **(Optional)** Create a Knowledge Base for your private data
2. **Configure the agent** – Choose a model, define instructions
3. **Add Action Groups** – Define APIs the agent can call
4. **Associate Knowledge Bases** – Connect data sources
5. **Test** – Use the console or `TSTALIASID` to test
6. **Deploy** – Create an alias pointing to a version
7. **Integrate** – Call the agent from your application

---

## Project Structure

```
bedrock/
├── README.md                      # This summary document
├── requirements.txt               # Python dependencies
├── 01_first_prompt.py             # Basic inference request
├── 02_converse_api.py             # Converse API with system prompts
├── 03_streaming.py                # Streaming responses with ConverseStream
├── 04_multi_turn_conversation.py  # Multi-turn conversation example
├── 05_tool_use.py                 # Tool use / function calling
├── 06_guardrails.py               # Applying guardrails
└── 07_ai_agent.py                 # Building an AI agent
```

---

## Key Takeaways

1. **Use the Converse API** – It's model-agnostic and the recommended approach for new projects
2. **System prompts matter** – They set the persona, tone, and constraints for the model
3. **Manage conversation history** – Include all messages for context in multi-turn conversations
4. **Tool use enables real actions** – Models can call your functions to interact with external systems
5. **Guardrails add safety** – Always apply content filters in production applications
6. **Agents orchestrate everything** – Combine models, tools, and knowledge bases for autonomous workflows

---

## Useful Links

- [Amazon Bedrock Documentation](https://docs.aws.amazon.com/bedrock/latest/userguide/what-is-bedrock.html)
- [Bedrock Quickstart Guide](https://docs.aws.amazon.com/bedrock/latest/userguide/getting-started.html)
- [AWS Bedrock Samples (GitHub)](https://github.com/aws-samples/amazon-bedrock-samples)
- [Converse API Reference](https://docs.aws.amazon.com/bedrock/latest/userguide/conversation-inference.html)
- [Bedrock Agents Guide](https://docs.aws.amazon.com/bedrock/latest/userguide/agents.html)
- [Bedrock Pricing](https://aws.amazon.com/bedrock/pricing/)
