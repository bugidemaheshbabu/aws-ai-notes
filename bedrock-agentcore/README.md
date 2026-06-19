# Amazon Bedrock AgentCore – Learning Plan

## What is Amazon Bedrock AgentCore?

AgentCore is an **agentic platform** for building, deploying, and operating agents **at enterprise scale** using **any framework** (Strands, LangGraph, CrewAI, Google ADK, OpenAI Agents SDK) and **any model** (Bedrock, OpenAI, Google Gemini, Anthropic direct). It handles scaling, security isolation, identity, observability, and infrastructure — so you focus on agent logic.

---

## Core Services

| Service | Purpose |
|---|---|
| **Runtime** | Serverless microVM hosting for agents with fast cold starts and session isolation |
| **Harness** | Managed agent loop — declare model + prompt + tools in config, no code |
| **Memory** | Short-term (conversation) + long-term (cross-session) context storage |
| **Gateway** | Convert APIs/Lambda into MCP-compatible tools for agents |
| **Identity** | OAuth/IAM inbound + outbound authentication management |
| **Code Interpreter** | Sandboxed Python/JS/TS execution environment |
| **Browser** | Cloud-based browser runtime (Playwright, BrowserUse) |
| **Observability** | OpenTelemetry traces, logs, metrics → CloudWatch |
| **Evaluations** | Automated quality assessment of agent performance |
| **Optimization** | AI-generated recommendations + A/B testing |
| **Policy** | Cedar-based rules for deterministic guardrails on tool access |
| **Registry** | Centralized catalog for agents, tools, MCP servers |
| **Payments** | Microtransaction support via x402 protocol |

---

## Architecture

```
┌──────────────────────────────────────────────────────────────┐
│                    AgentCore Platform                          │
│                                                               │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐       │
│  │   Runtime     │  │   Gateway    │  │   Memory     │       │
│  │  (microVMs)   │  │  (MCP/APIs)  │  │ (short+long) │       │
│  └──────┬───────┘  └──────┬───────┘  └──────┬───────┘       │
│         │                  │                  │               │
│         └──────────────────┼──────────────────┘               │
│                            │                                  │
│  ┌──────────────┐  ┌──────┴───────┐  ┌──────────────┐       │
│  │   Identity    │  │  Your Agent  │  │ Observability│       │
│  │  (OAuth/IAM)  │  │  Code/Config │  │  (OTEL/CW)   │       │
│  └──────────────┘  └──────┬───────┘  └──────────────┘       │
│                            │                                  │
│  ┌──────────────┐  ┌──────┴───────┐  ┌──────────────┐       │
│  │    Browser    │  │    Code      │  │  Evaluations │       │
│  │    Tool       │  │  Interpreter │  │  & Optimize  │       │
│  └──────────────┘  └──────────────┘  └──────────────┘       │
└──────────────────────────────────────────────────────────────┘
         Supports: Strands | LangGraph | CrewAI | Google ADK | OpenAI SDK
         Models:   Bedrock | OpenAI | Gemini | Anthropic | Any
```

---

## CLI Workflow (Quick Reference)

```bash
# Install
npm install -g @aws/agentcore

# Create project (interactive wizard)
agentcore create

# Local dev with hot reload + browser inspector
agentcore dev

# Deploy to AWS
agentcore deploy

# Invoke
agentcore invoke --prompt "Hello"

# Add capabilities
agentcore add memory
agentcore add gateway
agentcore add credential

# Logs & traces
agentcore logs --since 30m
agentcore traces list

# Clean up
agentcore remove all && agentcore deploy
```

---

## Project Structure

```
MyAgent/
├── agentcore/
│   ├── agentcore.json      # Project & resource config
│   ├── aws-targets.json    # Deployment target (account/region)
│   └── cdk/                # CDK infrastructure (auto-managed)
└── app/
    └── MyAgent/
        ├── main.py         # Agent entrypoint
        └── pyproject.toml  # Python dependencies
```

---

## Learning Path

| # | File | Topic |
|---|---|---|
| 1 | `01_install_and_create.sh` | Install CLI, create project, project structure |
| 2 | `02_strands_agent.py` | Build an agent with Strands Agents SDK |
| 3 | `03_gateway_tools.py` | Expose APIs as MCP tools via Gateway |
| 4 | `04_memory_agent.py` | Short-term + long-term memory |
| 5 | `05_deploy_invoke.sh` | Deploy, invoke, logs, and cleanup |

---

## Bedrock Agents vs AgentCore

| Aspect | Bedrock Agents | AgentCore |
|---|---|---|
| **Control** | AWS-managed orchestration loop | You write the loop (any framework) |
| **Framework** | Bedrock-native only | Strands, LangGraph, CrewAI, Google ADK, OpenAI SDK |
| **Models** | Bedrock models only | Any model (Bedrock, OpenAI, Gemini, etc.) |
| **Infrastructure** | Fully managed | Serverless microVM hosting you deploy to |
| **Best For** | Quick agent setups | Production-grade, multi-framework, multi-model agents |

---

## Prerequisites

- Node.js 20+ and npm (for AgentCore CLI)
- Python 3.10+ (for agent code)
- AWS account with credentials configured
- IAM permissions for AgentCore APIs

---

## Useful Links

- [AgentCore Documentation](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/what-is-bedrock-agentcore.html)
- [Get Started with AgentCore CLI](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/agentcore-get-started-cli.html)
- [Runtime How It Works](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/runtime-how-it-works.html)
- [AgentCore Harness (Preview)](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/harness.html)
- [AgentCore Code Samples (GitHub)](https://github.com/awslabs/amazon-bedrock-agentcore-samples)
- [AgentCore CLI (GitHub)](https://github.com/aws/agentcore-cli)
