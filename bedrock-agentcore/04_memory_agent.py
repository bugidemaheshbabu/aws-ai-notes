# 04_memory_agent.py
# Bedrock AgentCore – Step 4: Memory
# AgentCore Memory provides short-term and long-term memory for agents.

"""
AgentCore Memory types:

1. SHORT-TERM MEMORY (Conversation Memory)
   - Maintains context within a single session
   - Stores messages, tool calls, and responses
   - Cleared when the session ends
   - Like the "messages" array in a chat API

2. LONG-TERM MEMORY (Persistent Memory)
   - Persists across sessions
   - Stores learned facts, user preferences, past interactions
   - Shared across agents if configured
   - Semantic search for relevant memories
"""

# =====================================================
# EXAMPLE 1: Adding Memory via CLI
# =====================================================

MEMORY_CLI_SETUP = """
# Add memory to your AgentCore project:

agentcore add memory

# The wizard asks:
# - Memory type: short-term, long-term, or both
# - For long-term: storage configuration
# - Memory store name

# This adds to agentcore.json:
{
  "memoryStores": [
    {
      "name": "AgentMemory",
      "shortTermMemory": {
        "enabled": true
      },
      "longTermMemory": {
        "enabled": true,
        "retrievalStrategy": "SEMANTIC_SEARCH"
      }
    }
  ]
}

# Deploy to provision:
agentcore deploy
"""


# =====================================================
# EXAMPLE 2: Agent with Short-term Memory (Strands)
# =====================================================

SHORT_TERM_EXAMPLE = '''
# Short-term memory maintains conversation context within a session
# Strands handles this automatically via its conversation history

from strands import Agent
from strands.models.bedrock import BedrockModel

model = BedrockModel(model_id="anthropic.claude-sonnet-4-20250514")
agent = Agent(
    model=model,
    system_prompt="You are a helpful assistant. Remember what the user tells you."
)

# Turn 1: Tell the agent something
response = agent("My name is Alice and I live in Seattle.")
print(f"Turn 1: {response}")

# Turn 2: The agent remembers (conversation history is maintained)
response = agent("What is my name and where do I live?")
print(f"Turn 2: {response}")
# Output: Your name is Alice and you live in Seattle.

# Turn 3: Continue building context
response = agent("I work as a software engineer at AWS.")
print(f"Turn 3: {response}")

response = agent("Summarize everything you know about me.")
print(f"Turn 4: {response}")
# Output: Your name is Alice, you live in Seattle, and you work as a software engineer at AWS.
'''


# =====================================================
# EXAMPLE 3: Agent with Long-term Memory
# =====================================================

LONG_TERM_EXAMPLE = '''
# Long-term memory persists across sessions
# Uses AgentCore Memory service for storage and retrieval

from strands import Agent, tool
from strands.models.bedrock import BedrockModel
import boto3
import json


# Connect to AgentCore Memory
memory_client = boto3.client("bedrock-agentcore")

MEMORY_STORE_ID = "your-memory-store-id"  # From agentcore deploy output


@tool
def remember(fact: str, category: str = "general") -> str:
    """
    Store a fact in long-term memory for future sessions.
    Args:
        fact: The fact or information to remember
        category: Category for organizing memories (e.g., "preferences", "history")
    """
    memory_client.create_memory(
        memoryStoreId=MEMORY_STORE_ID,
        content=fact,
        metadata={"category": category}
    )
    return f"Remembered: {fact}"


@tool
def recall(query: str) -> str:
    """
    Search long-term memory for relevant information.
    Args:
        query: What to search for in memory
    """
    response = memory_client.search_memory(
        memoryStoreId=MEMORY_STORE_ID,
        query=query,
        maxResults=5
    )
    
    memories = []
    for item in response.get("results", []):
        memories.append(item["content"])
    
    if memories:
        return json.dumps({"memories": memories})
    return "No relevant memories found."


# Create the agent with memory tools
model = BedrockModel(model_id="anthropic.claude-sonnet-4-20250514")
agent = Agent(
    model=model,
    tools=[remember, recall],
    system_prompt=(
        "You are a personal assistant with long-term memory. "
        "Use the 'remember' tool to store important facts the user tells you. "
        "Use the 'recall' tool to retrieve past memories when relevant. "
        "Always check your memory when the user asks about something you might know."
    )
)

# Session 1: Store information
response = agent("Remember that my favorite color is blue and I prefer dark mode.")
print(f"Session 1: {response}")

# Session 2 (new session, same memory store):
# The agent can recall memories from previous sessions
response = agent("What are my preferences?")
print(f"Session 2: {response}")
'''


# =====================================================
# EXAMPLE 4: Shared Memory Across Agents
# =====================================================

SHARED_MEMORY_EXAMPLE = '''
# Multiple agents can share the same memory store
# This enables collaborative agent systems

# Agent 1: Research Agent - stores findings
research_agent = Agent(
    model=model,
    tools=[remember, recall, search_web],
    system_prompt="You are a research agent. Store your findings in memory."
)

# Agent 2: Summary Agent - reads research findings
summary_agent = Agent(
    model=model,
    tools=[recall],
    system_prompt="You summarize information from the research memory."
)

# Research agent stores findings
research_agent("Research the latest AWS announcements and remember the key points.")

# Summary agent accesses the same memory store
summary_agent("Recall and summarize the latest research findings.")
'''


# =====================================================
# EXAMPLE 5: Memory with AgentCore Harness (Preview)
# =====================================================

HARNESS_MEMORY_CONFIG = """
# With AgentCore Harness, memory is configured declaratively
# in agentcore.json — no code needed:

{
  "agents": [
    {
      "name": "MemoryAgent",
      "harness": {
        "model": "anthropic.claude-sonnet-4-20250514",
        "systemPrompt": "You are a helpful assistant with memory.",
        "memory": {
          "memoryStoreId": "your-memory-store-id",
          "shortTermMemory": true,
          "longTermMemory": true,
          "autoRemember": true
        }
      }
    }
  ]
}

# With autoRemember enabled, the harness automatically extracts
# and stores important facts from conversations without explicit
# tool calls.
"""


def main():
    print("=" * 60)
    print("AgentCore Memory – Learning Guide")
    print("=" * 60)

    print("\n--- CLI Setup ---")
    print(MEMORY_CLI_SETUP)

    print("\n--- Short-term Memory Example ---")
    print(SHORT_TERM_EXAMPLE)

    print("\n--- Long-term Memory Example ---")
    print(LONG_TERM_EXAMPLE)

    print("\n--- Shared Memory Across Agents ---")
    print(SHARED_MEMORY_EXAMPLE)

    print("\n--- Harness Memory Config (Preview) ---")
    print(HARNESS_MEMORY_CONFIG)

    print("\n" + "=" * 60)
    print("Summary: Memory makes agents context-aware")
    print("=" * 60)
    print("""
  Short-term: Conversation context within a session
  Long-term:  Persistent facts across sessions
  Shared:     Multiple agents reading/writing same store
  Harness:    Declarative config, auto-remember
  
  CLI commands:
    agentcore add memory      # Add memory store
    agentcore deploy          # Provision resources
    
  Next: See 05_deploy_invoke.sh for deployment
    """)


if __name__ == "__main__":
    main()
