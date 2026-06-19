# 03_add_action_group.py
# Bedrock Agents – Step 3: Add an Action Group
# Defines the actions (APIs) the agent can call via an OpenAPI schema.

import json
import boto3
from botocore.exceptions import ClientError

AGENT_NAME = "DateTimeAssistant"
LAMBDA_FUNCTION_NAME = "bedrock-agent-datetime-handler"
ACTION_GROUP_NAME = "DateTimeActions"


def get_openapi_schema():
    """
    Define the OpenAPI schema for the action group.
    This tells the agent what APIs are available, what parameters they need,
    and what they return.
    """
    return json.dumps({
        "openapi": "3.0.0",
        "info": {
            "title": "DateTime API",
            "version": "1.0.0",
            "description": "API for getting current time and calculating date differences"
        },
        "paths": {
            "/get-current-time": {
                "get": {
                    "summary": "Get the current date and time",
                    "description": "Returns the current UTC date, time, day of week, and ISO timestamp",
                    "operationId": "getCurrentTime",
                    "responses": {
                        "200": {
                            "description": "Current date and time information",
                            "content": {
                                "application/json": {
                                    "schema": {
                                        "type": "object",
                                        "properties": {
                                            "date": {"type": "string", "description": "Current date in YYYY-MM-DD"},
                                            "time": {"type": "string", "description": "Current time in HH:MM:SS UTC"},
                                            "day_of_week": {"type": "string", "description": "Day of the week"},
                                            "timestamp": {"type": "string", "description": "ISO 8601 timestamp"}
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            },
            "/get-date-diff": {
                "get": {
                    "summary": "Calculate the difference between two dates",
                    "description": "Returns the number of days between two dates",
                    "operationId": "getDateDifference",
                    "parameters": [
                        {
                            "name": "date1",
                            "in": "query",
                            "required": True,
                            "description": "First date in YYYY-MM-DD format",
                            "schema": {"type": "string"}
                        },
                        {
                            "name": "date2",
                            "in": "query",
                            "required": True,
                            "description": "Second date in YYYY-MM-DD format",
                            "schema": {"type": "string"}
                        }
                    ],
                    "responses": {
                        "200": {
                            "description": "Date difference result",
                            "content": {
                                "application/json": {
                                    "schema": {
                                        "type": "object",
                                        "properties": {
                                            "days_difference": {"type": "integer"},
                                            "date1": {"type": "string"},
                                            "date2": {"type": "string"}
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    })


def find_agent_id(bedrock_agent_client):
    """Find the agent ID by name."""
    agents = bedrock_agent_client.list_agents()
    for agent in agents["agentSummaries"]:
        if agent["agentName"] == AGENT_NAME:
            return agent["agentId"]
    raise ValueError(f"Agent '{AGENT_NAME}' not found. Run 02_create_agent.py first.")


def get_lambda_arn(lambda_client):
    """Get the Lambda function ARN."""
    response = lambda_client.get_function(FunctionName=LAMBDA_FUNCTION_NAME)
    return response["Configuration"]["FunctionArn"]


def add_action_group(bedrock_agent_client, agent_id, lambda_arn):
    """Add the action group to the agent."""
    try:
        response = bedrock_agent_client.create_agent_action_group(
            agentId=agent_id,
            agentVersion="DRAFT",
            actionGroupName=ACTION_GROUP_NAME,
            description="Actions for getting current time and calculating date differences",
            actionGroupExecutor={"lambda_": lambda_arn},
            apiSchema={"payload": get_openapi_schema()}
        )

        action_group_id = response["agentActionGroup"]["actionGroupId"]
        print(f"Created action group: {ACTION_GROUP_NAME}")
        print(f"Action Group ID: {action_group_id}")
        return action_group_id

    except ClientError as err:
        print(f"Error creating action group: {err}")
        raise


def prepare_agent(bedrock_agent_client, agent_id):
    """Prepare the agent for testing (packages all components)."""
    import time

    response = bedrock_agent_client.prepare_agent(agentId=agent_id)
    print("Preparing agent...")

    while True:
        response = bedrock_agent_client.get_agent(agentId=agent_id)
        status = response["agent"]["agentStatus"]
        print(f"  Status: {status}")

        if status == "PREPARED":
            print("Agent is prepared and ready for testing!")
            return True
        elif status == "FAILED":
            reasons = response["agent"].get("failureReasons", ["Unknown"])
            print(f"Agent preparation failed: {reasons}")
            return False

        time.sleep(3)


def main():
    bedrock_agent_client = boto3.client("bedrock-agent")
    lambda_client = boto3.client("lambda")

    print("=" * 60)
    print("Step 3: Adding Action Group to Bedrock Agent")
    print("=" * 60)

    # Find the agent
    agent_id = find_agent_id(bedrock_agent_client)
    print(f"Found agent: {agent_id}")

    # Get Lambda ARN
    lambda_arn = get_lambda_arn(lambda_client)
    print(f"Lambda ARN: {lambda_arn}")

    # Add the action group
    add_action_group(bedrock_agent_client, agent_id, lambda_arn)

    # Prepare the agent
    prepare_agent(bedrock_agent_client, agent_id)

    print(f"\nAgent '{AGENT_NAME}' is ready with action group '{ACTION_GROUP_NAME}'")
    print("Next: Run 04_invoke_agent.py to test the agent")


if __name__ == "__main__":
    main()
