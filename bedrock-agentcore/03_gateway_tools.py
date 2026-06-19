# 03_gateway_tools.py
# Bedrock AgentCore – Step 3: Gateway & Tools
# AgentCore Gateway converts your APIs, Lambda functions, and MCP servers
# into tools that any agent can use.

"""
AgentCore Gateway makes your existing backend services available to AI agents
as MCP-compatible tools. This means any agent (regardless of framework) can
discover and use your APIs.

Key concepts:
- Gateway Endpoint: A managed endpoint that hosts your tools
- Tool Sources: APIs, Lambda functions, or MCP servers you connect
- MCP Protocol: Model Context Protocol — standard for agent-tool communication
"""

# =====================================================
# EXAMPLE 1: Define Tools via OpenAPI Spec
# =====================================================

# When you run `agentcore add gateway`, it asks for:
# - Gateway name
# - Tool source type (Lambda, API, MCP server)
# - Configuration details

GATEWAY_CONFIG_EXAMPLE = """
# This is what gets added to agentcore/agentcore.json
# when you run: agentcore add gateway

{
  "gateways": [
    {
      "name": "WeatherGateway",
      "description": "Weather data tools for agents",
      "toolSources": [
        {
          "type": "LAMBDA",
          "name": "get-weather",
          "lambdaArn": "arn:aws:lambda:us-east-1:123456789:function:weather-api",
          "description": "Get current weather for a city"
        }
      ]
    }
  ]
}
"""


# =====================================================
# EXAMPLE 2: Lambda-backed Gateway Tool
# =====================================================

def get_lambda_tool_code():
    """
    Example Lambda function that serves as a Gateway tool.
    This Lambda can be exposed through AgentCore Gateway.
    """
    return '''
import json
import urllib.request

def lambda_handler(event, context):
    """
    Gateway tool handler.
    The event contains the tool invocation parameters.
    """
    tool_name = event.get("toolName", "")
    parameters = event.get("parameters", {})
    
    if tool_name == "get-weather":
        city = parameters.get("city", "London")
        # Simulated weather data (replace with real API call)
        result = {
            "city": city,
            "temperature": 22,
            "unit": "celsius",
            "condition": "Partly cloudy",
            "humidity": "65%",
            "wind": "12 km/h NW"
        }
    elif tool_name == "get-news":
        topic = parameters.get("topic", "technology")
        result = {
            "topic": topic,
            "headlines": [
                f"Latest developments in {topic}",
                f"Breaking: New {topic} announcement",
                f"{topic.title()} trends for 2025"
            ]
        }
    else:
        result = {"error": f"Unknown tool: {tool_name}"}
    
    return {
        "statusCode": 200,
        "body": json.dumps(result)
    }
'''


# =====================================================
# EXAMPLE 3: Using Gateway Tools in a Strands Agent
# =====================================================

AGENT_WITH_GATEWAY = '''
# Agent that uses tools exposed through AgentCore Gateway
# The Gateway makes remote tools available as if they were local

from strands import Agent, tool
from strands.models.bedrock import BedrockModel
import boto3
import json


# Option A: Direct MCP connection to Gateway endpoint
# The gateway endpoint is an MCP server that your agent connects to

from strands.tools.mcp import MCPClient

mcp_client = MCPClient(
    # Gateway endpoint URL provided after deployment
    server_url="https://gateway-xxxxx.agentcore.us-east-1.amazonaws.com",
    # Authentication handled by AgentCore Identity
)

model = BedrockModel(model_id="anthropic.claude-sonnet-4-20250514")
agent = Agent(
    model=model,
    tools=[mcp_client],  # All gateway tools available
    system_prompt="You have access to weather and news tools."
)

response = agent("What is the weather in Tokyo?")
print(response)
'''


# =====================================================
# EXAMPLE 4: Creating a Gateway via Python SDK
# =====================================================

def create_gateway_example():
    """
    Example of creating a Gateway programmatically.
    Normally you'd use `agentcore add gateway` instead.
    """
    print("=" * 60)
    print("AgentCore Gateway – Programmatic Creation")
    print("=" * 60)

    print("""
  Creating a Gateway via AgentCore CLI (recommended):
  
    # Add a gateway to your project
    agentcore add gateway
    
    # The wizard will ask:
    # - Gateway name
    # - Tool source type (Lambda, OpenAPI, MCP server)
    # - Connection details
    
    # Deploy to provision the gateway
    agentcore deploy
    
    # The gateway endpoint URL is shown after deployment
  
  Creating a Gateway via AWS SDK:
  """)

    # SDK example (illustrative — requires AgentCore SDK)
    code = '''
import boto3

client = boto3.client("bedrock-agentcore")

# Create a gateway
response = client.create_gateway(
    name="MyToolGateway",
    description="Gateway for weather and news tools",
    toolSources=[
        {
            "name": "weather-tool",
            "type": "LAMBDA",
            "lambdaConfig": {
                "lambdaArn": "arn:aws:lambda:us-east-1:123456789:function:weather-api"
            },
            "description": "Get weather data for any city",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "City name"}
                },
                "required": ["city"]
            }
        }
    ]
)

gateway_id = response["gatewayId"]
endpoint_url = response["endpointUrl"]
print(f"Gateway created: {gateway_id}")
print(f"MCP endpoint: {endpoint_url}")
'''
    print(code)


# =====================================================
# EXAMPLE 5: Connecting to Existing MCP Servers
# =====================================================

def show_mcp_integration():
    """Show how to connect to existing MCP servers via Gateway."""
    print("\n" + "=" * 60)
    print("Connecting to Existing MCP Servers")
    print("=" * 60)

    print("""
  AgentCore Gateway can proxy requests to existing MCP servers,
  adding authentication, rate limiting, and observability.
  
  Supported integrations include:
  - Salesforce
  - Zoom
  - JIRA
  - Slack
  - GitHub
  - Custom MCP servers
  
  CLI setup:
    agentcore add gateway
    # Select "MCP Server" as source type
    # Provide the MCP server URL
    # Configure authentication (OAuth, API key)
  
  Gateway Config in agentcore.json:
  {
    "gateways": [
      {
        "name": "SlackGateway",
        "toolSources": [
          {
            "type": "MCP",
            "name": "slack-tools",
            "mcpConfig": {
              "serverUrl": "https://mcp-slack.example.com",
              "authType": "OAUTH"
            }
          }
        ]
      }
    ]
  }
    """)


def main():
    create_gateway_example()
    show_mcp_integration()

    print("\n" + "=" * 60)
    print("Summary: Gateway connects your backend to agents")
    print("=" * 60)
    print("""
  1. Define tools (Lambda, API, or MCP server)
  2. Add gateway: agentcore add gateway
  3. Deploy: agentcore deploy
  4. Use in agent: connect via MCP client
  
  Next: See 04_memory_agent.py for memory management
    """)


if __name__ == "__main__":
    main()
