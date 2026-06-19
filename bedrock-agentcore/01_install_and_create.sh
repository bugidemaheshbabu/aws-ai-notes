#!/bin/bash
# 01_install_and_create.sh
# Bedrock AgentCore – Step 1: Install CLI & Create Project
# Walks through installing the AgentCore CLI and scaffolding a new project.

echo "=============================================="
echo " AgentCore – Install CLI & Create Project"
echo "=============================================="

# --------------------------------------------------
# Step 1: Install the AgentCore CLI (requires Node.js 20+)
# --------------------------------------------------
echo ""
echo "--- Step 1: Install AgentCore CLI ---"
echo "Run: npm install -g @aws/agentcore"
echo ""
echo "For preview features (harness, config-based agents):"
echo "Run: npm install -g @aws/agentcore@preview"
echo ""
echo "Verify: agentcore --version"
echo ""

# --------------------------------------------------
# Step 2: Create a new project (interactive wizard)
# --------------------------------------------------
echo "--- Step 2: Create a Project ---"
echo ""
echo "Interactive mode:"
echo "  agentcore create"
echo ""
echo "The wizard asks for:"
echo "  - Framework:       Strands Agents (recommended), LangGraph, Google ADK, OpenAI SDK"
echo "  - Model provider:  Amazon Bedrock, Anthropic, OpenAI, Gemini"
echo "  - Memory:          None, short-term only, or short+long-term"
echo "  - Build type:      CodeZip (default) or Container"
echo ""
echo "Non-interactive mode:"
echo "  agentcore create \\"
echo "    --name MyAgent \\"
echo "    --framework Strands \\"
echo "    --model-provider Bedrock \\"
echo "    --memory none \\"
echo "    --build CodeZip"
echo ""

# --------------------------------------------------
# Step 3: Project structure
# --------------------------------------------------
echo "--- Step 3: Project Structure ---"
echo ""
echo "  MyAgent/"
echo "  ├── agentcore/"
echo "  │   ├── agentcore.json      # Project & resource config"
echo "  │   ├── aws-targets.json    # Deployment target (account/region)"
echo "  │   └── cdk/                # CDK infrastructure (auto-managed)"
echo "  └── app/"
echo "      └── MyAgent/"
echo "          ├── main.py         # Agent entrypoint"
echo "          └── pyproject.toml  # Python dependencies"
echo ""

# --------------------------------------------------
# Step 4: Local development
# --------------------------------------------------
echo "--- Step 4: Local Development ---"
echo ""
echo "  cd MyAgent"
echo "  agentcore dev"
echo ""
echo "This will:"
echo "  - Create a Python virtual environment"
echo "  - Install dependencies"
echo "  - Start a local server with hot reload"
echo "  - Open the agent inspector in your browser"
echo ""
echo "Useful flags:"
echo "  --no-browser    Use terminal TUI instead of browser"
echo "  --no-traces     Disable writing traces"
echo "  --logs          Tail server logs"
echo "  --port <N>      Pin the dev port"
echo ""

echo "=============================================="
echo " Next: See 02_strands_agent.py for agent code"
echo "=============================================="
