# 07_ai_agent.py
# Amazon Bedrock - Building an AI Agent
# Demonstrates creating and invoking a Bedrock Agent with action groups

import json
import time
import boto3
from botocore.exceptions import ClientError


def create_agent(bedrock_agent_client, agent_name, model_id, role_arn):
    """
    Create a Bedrock Agent.
    """
    response = bedrock_agent_client.create_agent(
        agentName=agent_name,
        foundationModel=model_id,
        agentResourceRoleArn=role_arn,
        instruction=(
            "You are a helpful travel assistant. You help users plan trips by "
            "looking up flight information and hotel availability. Always confirm "
            "details with the user before making any bookings."
        ),
        idleSessionTTLInSeconds=600
    )

    agent_id = response["agent"]["agentId"]
    print(f"Created agent: {agent_name} (ID: {agent_id})")
    return agent_id


def add_action_group(bedrock_agent_client, agent_id):
    """
    Add an action group to the agent.
    An action group defines the APIs the agent can call.
    """
    # Define the API schema for the action group
    api_schema = {
        "openapi": "3.0.0",
        "info": {
            "title": "Travel API",
            "version": "1.0.0",
            "description": "API for searching flights and hotels"
        },
        "paths": {
            "/searchFlights": {
                "post": {
                    "summary": "Search for available flights",
                    "description": "Search for flights between two cities on a given date",
                    "operationId": "searchFlights",
                    "requestBody": {
                        "content": {
                            "application/json": {
                                "schema": {
                                    "type": "object",
                                    "properties": {
                                        "origin": {
                                            "type": "string",
                                            "description": "Departure city or airport code"
                                        },
                                        "destination": {
                                            "type": "string",
                                            "description": "Arrival city or airport code"
                                        },
                                        "date": {
                                            "type": "string",
                                            "description": "Travel date in YYYY-MM-DD format"
                                        }
                                    },
                                    "required": ["origin", "destination", "date"]
                                }
                            }
                        }
                    },
                    "responses": {
                        "200": {
                            "description": "List of available flights"
                        }
                    }
                }
            },
            "/searchHotels": {
                "post": {
                    "summary": "Search for available hotels",
                    "description": "Search for hotels in a city for given dates",
                    "operationId": "searchHotels",
                    "requestBody": {
                        "content": {
                            "application/json": {
                                "schema": {
                                    "type": "object",
                                    "properties": {
                                        "city": {
                                            "type": "string",
                                            "description": "City to search for hotels"
                                        },
                                        "checkIn": {
                                            "type": "string",
                                            "description": "Check-in date in YYYY-MM-DD format"
                                        },
                                        "checkOut": {
                                            "type": "string",
                                            "description": "Check-out date in YYYY-MM-DD format"
                                        }
                                    },
                                    "required": ["city", "checkIn", "checkOut"]
                                }
                            }
                        }
                    },
                    "responses": {
                        "200": {
                            "description": "List of available hotels"
                        }
                    }
                }
            }
        }
    }

    response = bedrock_agent_client.create_agent_action_group(
        agentId=agent_id,
        agentVersion="DRAFT",
        actionGroupName="TravelActions",
        description="Actions for searching flights and hotels",
        actionGroupExecutor={"customControl": "RETURN_CONTROL"},
        apiSchema={"payload": json.dumps(api_schema)}
    )

    print(f"Added action group: TravelActions")
    return response


def prepare_agent(bedrock_agent_client, agent_id):
    """Prepare the agent for testing."""
    bedrock_agent_client.prepare_agent(agentId=agent_id)
    print("Preparing agent...")

    # Wait for the agent to be ready
    while True:
        response = bedrock_agent_client.get_agent(agentId=agent_id)
        status = response["agent"]["agentStatus"]
        if status == "PREPARED":
            print("Agent is ready!")
            break
        elif status == "FAILED":
            print(f"Agent preparation failed: {response['agent'].get('failureReasons', 'Unknown')}")
            break
        time.sleep(2)


def invoke_agent(bedrock_agent_runtime_client, agent_id, session_id, user_input):
    """
    Invoke the agent with user input.
    """
    response = bedrock_agent_runtime_client.invoke_agent(
        agentId=agent_id,
        agentAliasId="TSTALIASID",  # Test alias
        sessionId=session_id,
        inputText=user_input
    )

    # Process the response stream
    full_response = ""
    for event in response["completion"]:
        if "chunk" in event:
            chunk = event["chunk"]
            if "bytes" in chunk:
                text = chunk["bytes"].decode("utf-8")
                full_response += text

        elif "returnControl" in event:
            # The agent wants to call an action
            invocation = event["returnControl"]
            print(f"\n  Agent wants to call: {invocation}")

    return full_response


def main():
    """
    Main function demonstrating the AI Agent workflow.

    Prerequisites:
    1. Create an IAM role for the agent with Bedrock permissions
    2. Configure the role ARN below
    """

    # Configuration
    model_id = "anthropic.claude-sonnet-4-20250514"
    agent_name = "TravelAssistantAgent"
    # Replace with your IAM role ARN that has Bedrock agent permissions
    role_arn = "arn:aws:iam::YOUR_ACCOUNT_ID:role/AmazonBedrockAgentRole"

    print("=" * 60)
    print("Amazon Bedrock AI Agent - Travel Assistant")
    print("=" * 60)

    if "YOUR_ACCOUNT_ID" in role_arn:
        print("""
  To run this agent example, you need to:

  1. Create an IAM role for Bedrock Agents:
     - Go to IAM Console → Roles → Create Role
     - Select "AWS Service" → "Bedrock"
     - Attach policies: AmazonBedrockFullAccess
     - Name it: AmazonBedrockAgentRole

  2. Update the 'role_arn' variable with your role ARN

  3. Ensure your AWS credentials have bedrock-agent permissions

  Alternatively, create an agent in the AWS Bedrock Console:
  - Go to Amazon Bedrock → Agents → Create Agent
  - Follow the wizard to set up the model, instructions, and action groups
  - Test it directly in the console playground

  Agent Workflow:
  ┌──────────────┐
  │  User Input  │
  └──────┬───────┘
         │
  ┌──────▼───────────────────────────────────────┐
  │              Bedrock Agent                    │
  │                                               │
  │  1. Understand user request                   │
  │  2. Break into sub-tasks                      │
  │  3. Call Action Groups (APIs) as needed        │
  │  4. Query Knowledge Bases for context          │
  │  5. Generate response                          │
  │                                               │
  │  ┌──────────────┐    ┌──────────────────┐     │
  │  │ Action Groups │    │ Knowledge Bases  │     │
  │  │ (Flight API)  │    │ (Travel guides)  │     │
  │  │ (Hotel API)   │    │ (FAQ documents)  │     │
  │  └──────────────┘    └──────────────────┘     │
  └──────┬───────────────────────────────────────┘
         │
  ┌──────▼───────┐
  │Agent Response │
  └──────────────┘
""")
        return

    try:
        bedrock_agent_client = boto3.client(service_name="bedrock-agent")
        bedrock_agent_runtime = boto3.client(service_name="bedrock-agent-runtime")

        # Step 1: Create the agent
        agent_id = create_agent(bedrock_agent_client, agent_name, model_id, role_arn)

        # Step 2: Add action groups
        add_action_group(bedrock_agent_client, agent_id)

        # Step 3: Prepare the agent
        prepare_agent(bedrock_agent_client, agent_id)

        # Step 4: Invoke the agent
        session_id = "test-session-001"

        print("\n--- Invoking Agent ---")
        response = invoke_agent(
            bedrock_agent_runtime, agent_id, session_id,
            "I want to fly from New York to London on December 15th. Can you find flights?"
        )
        print(f"\nAgent: {response}")

    except ClientError as err:
        print(f"Error: {err.response['Error']['Message']}")


if __name__ == "__main__":
    main()
