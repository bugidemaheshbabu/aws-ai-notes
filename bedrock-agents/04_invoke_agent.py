# 04_invoke_agent.py
# Bedrock Agents – Step 4: Invoke the Agent
# Calls InvokeAgent with user input and processes the streaming response.
# Also demonstrates multi-turn conversations and trace inspection.

import uuid
import json
import boto3
from botocore.exceptions import ClientError

AGENT_NAME = "DateTimeAssistant"


def find_agent_id(bedrock_agent_client):
    """Find the agent ID by name."""
    agents = bedrock_agent_client.list_agents()
    for agent in agents["agentSummaries"]:
        if agent["agentName"] == AGENT_NAME:
            return agent["agentId"]
    raise ValueError(f"Agent '{AGENT_NAME}' not found.")


def invoke_agent(runtime_client, agent_id, session_id, user_input, enable_trace=False):
    """
    Invoke the agent with user input and process the streaming response.
    Returns the agent's text response.
    """
    print(f"\nUser: {user_input}")
    print("-" * 50)

    params = {
        "agentId": agent_id,
        "agentAliasId": "TSTALIASID",  # Test alias (always available)
        "sessionId": session_id,
        "inputText": user_input,
    }

    if enable_trace:
        params["enableTrace"] = True

    response = runtime_client.invoke_agent(**params)

    # Process the streaming response
    full_response = ""
    traces = []

    for event in response["completion"]:
        # Text chunk from the agent
        if "chunk" in event:
            chunk_data = event["chunk"]
            if "bytes" in chunk_data:
                text = chunk_data["bytes"].decode("utf-8")
                full_response += text

        # Trace events (agent's reasoning steps)
        if "trace" in event and enable_trace:
            trace = event["trace"].get("trace", {})
            traces.append(trace)

    print(f"Agent: {full_response}")

    # Print trace summary if enabled
    if traces:
        print(f"\n  Trace steps: {len(traces)}")
        for i, trace in enumerate(traces):
            if "orchestrationTrace" in trace:
                orch = trace["orchestrationTrace"]
                if "rationale" in orch:
                    text = orch["rationale"].get("text", "")
                    print(f"  [{i+1}] Rationale: {text[:100]}...")
                if "invocationInput" in orch:
                    inv = orch["invocationInput"]
                    inv_type = inv.get("invocationType", "unknown")
                    print(f"  [{i+1}] Invocation: {inv_type}")
                if "observation" in orch:
                    obs_type = orch["observation"].get("type", "unknown")
                    print(f"  [{i+1}] Observation: {obs_type}")

    return full_response


def demo_single_query(runtime_client, agent_id):
    """Demo: Single query to the agent."""
    print("\n" + "=" * 60)
    print("Demo 1: Single Query")
    print("=" * 60)

    session_id = str(uuid.uuid4())
    invoke_agent(runtime_client, agent_id, session_id, "What is the current date and time?")


def demo_multi_turn(runtime_client, agent_id):
    """Demo: Multi-turn conversation (same session)."""
    print("\n" + "=" * 60)
    print("Demo 2: Multi-turn Conversation")
    print("=" * 60)

    session_id = str(uuid.uuid4())  # Same session ID for all turns

    invoke_agent(runtime_client, agent_id, session_id,
                 "What is today's date?")

    invoke_agent(runtime_client, agent_id, session_id,
                 "How many days between 2025-01-01 and 2025-12-31?")

    invoke_agent(runtime_client, agent_id, session_id,
                 "What about from today to New Year's 2026?")


def demo_with_trace(runtime_client, agent_id):
    """Demo: Query with trace enabled to see agent reasoning."""
    print("\n" + "=" * 60)
    print("Demo 3: Query with Trace (Agent Reasoning)")
    print("=" * 60)

    session_id = str(uuid.uuid4())
    invoke_agent(runtime_client, agent_id, session_id,
                 "What day of the week is it today?",
                 enable_trace=True)


def demo_interactive(runtime_client, agent_id):
    """Demo: Interactive chat with the agent."""
    print("\n" + "=" * 60)
    print("Demo 4: Interactive Chat")
    print("=" * 60)
    print("Type 'quit' to exit.\n")

    session_id = str(uuid.uuid4())

    while True:
        user_input = input("You: ").strip()
        if user_input.lower() in ("quit", "exit", "q"):
            print("Goodbye!")
            break
        if not user_input:
            continue

        try:
            invoke_agent(runtime_client, agent_id, session_id, user_input)
        except ClientError as err:
            print(f"Error: {err.response['Error']['Message']}")


def main():
    bedrock_agent_client = boto3.client("bedrock-agent")
    runtime_client = boto3.client("bedrock-agent-runtime")

    print("=" * 60)
    print("Step 4: Invoking Bedrock Agent")
    print("=" * 60)

    agent_id = find_agent_id(bedrock_agent_client)
    print(f"Using agent: {agent_id}")

    try:
        demo_single_query(runtime_client, agent_id)
        demo_multi_turn(runtime_client, agent_id)
        demo_with_trace(runtime_client, agent_id)
        # Uncomment for interactive mode:
        # demo_interactive(runtime_client, agent_id)

    except ClientError as err:
        print(f"Error: {err.response['Error']['Message']}")


if __name__ == "__main__":
    main()
