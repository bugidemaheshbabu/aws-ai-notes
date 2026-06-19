#!/bin/bash
# 05_deploy_invoke.sh
# Bedrock AgentCore – Step 5: Deploy, Invoke, Observe & Clean Up
# Complete lifecycle management of an AgentCore agent.

echo "=============================================="
echo " AgentCore – Deploy, Invoke & Manage"
echo "=============================================="

# --------------------------------------------------
# Step 1: Pre-deploy Check
# --------------------------------------------------
echo ""
echo "--- Step 1: Pre-deploy Check ---"
echo ""
echo "  # Preview what will change without deploying:"
echo "  agentcore deploy --plan"
echo ""
echo "  # Check current project status:"
echo "  agentcore status"
echo ""

# --------------------------------------------------
# Step 2: Deploy
# --------------------------------------------------
echo "--- Step 2: Deploy to AWS ---"
echo ""
echo "  agentcore deploy"
echo ""
echo "  This will:"
echo "  - Package your code (zip or container)"
echo "  - Use AWS CDK to provision resources"
echo "  - Create AgentCore Runtime endpoint"
echo "  - Configure CloudWatch logging"
echo ""
echo "  First deploy takes a few minutes (CDK bootstrap)."
echo "  Subsequent deploys are faster."
echo ""
echo "  Output includes:"
echo "  - Agent Runtime ARN"
echo "  - Endpoint URL"
echo "  - Gateway URLs (if configured)"
echo ""

# --------------------------------------------------
# Step 3: Invoke
# --------------------------------------------------
echo "--- Step 3: Invoke the Agent ---"
echo ""
echo "  # Simple invocation:"
echo "  agentcore invoke --prompt \"Hello, what can you do?\""
echo ""
echo "  # With a specific session ID:"
echo "  agentcore invoke --prompt \"Remember my name is Alice\" --session-id my-session-1"
echo ""
echo "  # Continue the conversation:"
echo "  agentcore invoke --prompt \"What is my name?\" --session-id my-session-1"
echo ""
echo "  # Invoke via AWS SDK (Python):"
cat << 'PYTHON_CODE'

  import boto3

  client = boto3.client("bedrock-agentcore")
  
  response = client.invoke_agent_runtime(
      agentRuntimeArn="arn:aws:bedrock-agentcore:us-east-1:123456789:agent-runtime/my-agent",
      endpointName="DEFAULT",
      runtimeSessionId="session-001",
      payload={"input": "Hello, what can you do?"}
  )
  
  for event in response["body"]:
      print(event)

PYTHON_CODE
echo ""

# --------------------------------------------------
# Step 4: Observe
# --------------------------------------------------
echo "--- Step 4: Logs & Traces ---"
echo ""
echo "  # Stream recent logs:"
echo "  agentcore logs"
echo ""
echo "  # Filter logs:"
echo "  agentcore logs --since 30m --level error"
echo "  agentcore logs --query \"timeout\""
echo ""
echo "  # List recent traces:"
echo "  agentcore traces list"
echo ""
echo "  # Get a specific trace:"
echo "  agentcore traces get <trace-id>"
echo ""
echo "  # Traces show:"
echo "  - Agent reasoning steps"
echo "  - Tool calls and results"
echo "  - Token usage"
echo "  - Latency per step"
echo "  - Error details"
echo ""

# --------------------------------------------------
# Step 5: Update & Iterate
# --------------------------------------------------
echo "--- Step 5: Update & Iterate ---"
echo ""
echo "  The development loop:"
echo ""
echo "  1. Edit app/MyAgent/main.py"
echo "  2. Test locally: agentcore dev"
echo "  3. Deploy: agentcore deploy"
echo "  4. Invoke: agentcore invoke --prompt \"test\""
echo "  5. Check logs: agentcore logs"
echo "  6. Repeat"
echo ""
echo "  Adding more capabilities:"
echo "  agentcore add agent         # Add a second agent"
echo "  agentcore add memory        # Add memory"
echo "  agentcore add gateway       # Add API gateway"
echo "  agentcore add credential    # Add API keys"
echo "  agentcore add evaluator     # Add quality evaluations"
echo ""

# --------------------------------------------------
# Step 6: Versioning & Endpoints
# --------------------------------------------------
echo "--- Step 6: Versioning ---"
echo ""
echo "  Each 'agentcore deploy' creates a new version."
echo "  The DEFAULT endpoint auto-updates to the latest version."
echo ""
echo "  Create custom endpoints for different environments:"
echo "  - dev endpoint → latest version"
echo "  - staging endpoint → tested version"
echo "  - prod endpoint → stable version"
echo ""

# --------------------------------------------------
# Step 7: Clean Up
# --------------------------------------------------
echo "--- Step 7: Clean Up ---"
echo ""
echo "  # Remove all resources from config:"
echo "  agentcore remove all"
echo ""
echo "  # Deploy the empty config to tear down AWS resources:"
echo "  agentcore deploy"
echo ""
echo "  This removes:"
echo "  - AgentCore Runtime"
echo "  - Endpoints"
echo "  - Gateway"
echo "  - Memory stores"
echo "  - CDK stacks"
echo ""

echo "=============================================="
echo " Complete AgentCore Lifecycle Summary"
echo "=============================================="
echo ""
echo "  Create:   agentcore create"
echo "  Dev:      agentcore dev"
echo "  Deploy:   agentcore deploy"
echo "  Invoke:   agentcore invoke --prompt \"...\""
echo "  Logs:     agentcore logs"
echo "  Traces:   agentcore traces list"
echo "  Status:   agentcore status"
echo "  Cleanup:  agentcore remove all && agentcore deploy"
echo ""
