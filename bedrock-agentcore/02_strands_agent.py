# 02_strands_agent.py
# Bedrock AgentCore – Step 2: Build an Agent with Strands Agents SDK
# Strands is the recommended framework for AgentCore.
# This is the agent entrypoint code that goes in app/MyAgent/main.py

# =====================================================
# EXAMPLE 1: Basic Strands Agent (minimal)
# =====================================================

"""
Basic Strands Agents example for AgentCore.
This is what `agentcore create` generates for you in main.py.
"""

from strands import Agent
from strands.models.bedrock import BedrockModel


def create_basic_agent():
    """Create a basic Strands agent using Bedrock."""
    model = BedrockModel(
        model_id="anthropic.claude-sonnet-4-20250514",
        region_name="us-east-1"
    )

    agent = Agent(
        model=model,
        system_prompt=(
            "You are a helpful assistant. "
            "Answer questions clearly and concisely."
        )
    )

    return agent


def demo_basic():
    """Demo: Basic single-turn interaction."""
    print("=" * 60)
    print("Demo 1: Basic Strands Agent")
    print("=" * 60)

    agent = create_basic_agent()
    response = agent("What are the key features of Amazon Bedrock AgentCore?")
    print(f"\nAgent: {response}")


# =====================================================
# EXAMPLE 2: Agent with Custom Tools
# =====================================================

import json
from datetime import datetime, timezone
from strands import Agent, tool
from strands.models.bedrock import BedrockModel


@tool
def get_current_time() -> str:
    """Get the current UTC date and time."""
    now = datetime.now(timezone.utc)
    return json.dumps({
        "date": now.strftime("%Y-%m-%d"),
        "time": now.strftime("%H:%M:%S UTC"),
        "day_of_week": now.strftime("%A"),
        "timestamp": now.isoformat()
    })


@tool
def calculate_days_between(date1: str, date2: str) -> str:
    """
    Calculate the number of days between two dates.
    Args:
        date1: First date in YYYY-MM-DD format
        date2: Second date in YYYY-MM-DD format
    """
    d1 = datetime.strptime(date1, "%Y-%m-%d")
    d2 = datetime.strptime(date2, "%Y-%m-%d")
    diff = abs((d2 - d1).days)
    return json.dumps({
        "days_difference": diff,
        "date1": date1,
        "date2": date2
    })


@tool
def search_web(query: str) -> str:
    """
    Search the web for information (simulated).
    Args:
        query: The search query
    """
    # In a real agent, this would call a search API
    return json.dumps({
        "query": query,
        "results": [
            {"title": f"Result about {query}", "snippet": f"Information about {query}..."}
        ],
        "note": "This is simulated search results"
    })


def create_tool_agent():
    """Create a Strands agent with custom tools."""
    model = BedrockModel(
        model_id="anthropic.claude-sonnet-4-20250514",
        region_name="us-east-1"
    )

    agent = Agent(
        model=model,
        tools=[get_current_time, calculate_days_between, search_web],
        system_prompt=(
            "You are a helpful assistant with access to tools. "
            "Use the get_current_time tool when asked about the current date/time. "
            "Use calculate_days_between for date arithmetic. "
            "Use search_web to look up information."
        )
    )

    return agent


def demo_tools():
    """Demo: Agent with tools."""
    print("\n" + "=" * 60)
    print("Demo 2: Agent with Custom Tools")
    print("=" * 60)

    agent = create_tool_agent()

    # The agent will automatically decide which tool to use
    print("\n--- Query 1: Current time ---")
    response = agent("What time is it right now?")
    print(f"Agent: {response}")

    print("\n--- Query 2: Date calculation ---")
    response = agent("How many days between 2025-01-01 and 2025-12-31?")
    print(f"Agent: {response}")

    print("\n--- Query 3: Search ---")
    response = agent("Search for information about Amazon Bedrock AgentCore")
    print(f"Agent: {response}")


# =====================================================
# EXAMPLE 3: Agent with Conversation History
# =====================================================

def demo_conversation():
    """Demo: Multi-turn conversation."""
    print("\n" + "=" * 60)
    print("Demo 3: Multi-turn Conversation")
    print("=" * 60)

    agent = create_tool_agent()

    # Strands maintains conversation history automatically
    print("\n--- Turn 1 ---")
    response = agent("What is today's date?")
    print(f"Agent: {response}")

    print("\n--- Turn 2 ---")
    response = agent("And what day of the week is it?")
    print(f"Agent: {response}")

    print("\n--- Turn 3 ---")
    response = agent("How many days until December 31st this year?")
    print(f"Agent: {response}")


# =====================================================
# EXAMPLE 4: AgentCore HTTP Entrypoint (for deployment)
# =====================================================

"""
When deploying to AgentCore Runtime, your main.py needs HTTP endpoints.
The AgentCore SDK handles this for you. Here's the pattern:
"""

AGENTCORE_ENTRYPOINT = '''
# main.py - AgentCore Runtime entrypoint
# This is what gets deployed to AgentCore Runtime

from strands import Agent, tool
from strands.models.bedrock import BedrockModel
from bedrock_agentcore.runtime import RuntimeApp

import json
from datetime import datetime, timezone


@tool
def get_current_time() -> str:
    """Get the current UTC date and time."""
    now = datetime.now(timezone.utc)
    return json.dumps({
        "date": now.strftime("%Y-%m-%d"),
        "time": now.strftime("%H:%M:%S UTC"),
        "day_of_week": now.strftime("%A")
    })


# Create the agent
model = BedrockModel(model_id="anthropic.claude-sonnet-4-20250514")
agent = Agent(
    model=model,
    tools=[get_current_time],
    system_prompt="You are a helpful assistant with date/time tools."
)

# Create the AgentCore Runtime app
app = RuntimeApp()

@app.invoke
def handle_invoke(input_text: str, session_id: str) -> str:
    """Handle incoming invocations from AgentCore Runtime."""
    response = agent(input_text)
    return str(response)

# Start the server
if __name__ == "__main__":
    app.run()
'''


def show_entrypoint():
    """Show the AgentCore Runtime entrypoint code."""
    print("\n" + "=" * 60)
    print("AgentCore Runtime Entrypoint (for deployment)")
    print("=" * 60)
    print(AGENTCORE_ENTRYPOINT)


if __name__ == "__main__":
    # Run demos (these work locally without AgentCore Runtime)
    try:
        demo_basic()
        demo_tools()
        demo_conversation()
    except ImportError:
        print("Install strands-agents first: pip install strands-agents strands-agents-tools")
        print("\nShowing AgentCore entrypoint code instead:")
        show_entrypoint()
    except Exception as e:
        print(f"Error: {e}")
        print("\nShowing AgentCore entrypoint code instead:")
        show_entrypoint()
