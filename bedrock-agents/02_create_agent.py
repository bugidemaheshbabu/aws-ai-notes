# 02_create_agent.py
# Bedrock Agents – Step 2: Create a Bedrock Agent
# Creates an agent with a foundation model, instructions, and an IAM role.

import json
import time
import boto3
from botocore.exceptions import ClientError

AGENT_NAME = "DateTimeAssistant"
MODEL_ID = "anthropic.claude-sonnet-4-20250514"
AGENT_ROLE_NAME = "AmazonBedrockAgentRole-DateTimeAssistant"


def create_agent_role(iam_client):
    """Create an IAM role that the Bedrock Agent will assume."""
    trust_policy = {
        "Version": "2012-10-17",
        "Statement": [
            {
                "Effect": "Allow",
                "Principal": {"Service": "bedrock.amazonaws.com"},
                "Action": "sts:AssumeRole"
            }
        ]
    }

    agent_policy = {
        "Version": "2012-10-17",
        "Statement": [
            {
                "Effect": "Allow",
                "Action": [
                    "bedrock:InvokeModel",
                    "bedrock:InvokeModelWithResponseStream"
                ],
                "Resource": "*"
            },
            {
                "Effect": "Allow",
                "Action": "lambda:InvokeFunction",
                "Resource": "*"
            }
        ]
    }

    try:
        response = iam_client.create_role(
            RoleName=AGENT_ROLE_NAME,
            AssumeRolePolicyDocument=json.dumps(trust_policy),
            Description="Role for Bedrock Agent"
        )
        role_arn = response["Role"]["Arn"]

        # Attach inline policy
        iam_client.put_role_policy(
            RoleName=AGENT_ROLE_NAME,
            PolicyName="BedrockAgentPolicy",
            PolicyDocument=json.dumps(agent_policy)
        )

        print(f"Created agent role: {AGENT_ROLE_NAME}")
        print(f"Role ARN: {role_arn}")

        print("Waiting 10s for IAM role propagation...")
        time.sleep(10)
        return role_arn

    except iam_client.exceptions.EntityAlreadyExistsException:
        response = iam_client.get_role(RoleName=AGENT_ROLE_NAME)
        role_arn = response["Role"]["Arn"]
        print(f"Agent role already exists: {role_arn}")
        return role_arn


def create_agent(bedrock_agent_client, role_arn):
    """Create the Bedrock Agent."""
    instructions = (
        "You are a helpful date and time assistant. "
        "You can tell users the current date and time, "
        "and calculate the difference between two dates. "
        "Always respond in a friendly and concise manner. "
        "When asked about the current time, use the get-current-time action. "
        "When asked about the difference between dates, use the get-date-diff action."
    )

    try:
        response = bedrock_agent_client.create_agent(
            agentName=AGENT_NAME,
            foundationModel=MODEL_ID,
            agentResourceRoleArn=role_arn,
            instruction=instructions,
            idleSessionTTLInSeconds=600,
            description="An agent that handles date and time queries"
        )

        agent_id = response["agent"]["agentId"]
        agent_status = response["agent"]["agentStatus"]

        print(f"Created agent: {AGENT_NAME}")
        print(f"Agent ID: {agent_id}")
        print(f"Status: {agent_status}")

        return agent_id

    except ClientError as err:
        if "already exists" in str(err).lower():
            # List agents to find existing one
            agents = bedrock_agent_client.list_agents()
            for agent in agents["agentSummaries"]:
                if agent["agentName"] == AGENT_NAME:
                    agent_id = agent["agentId"]
                    print(f"Agent already exists: {agent_id}")
                    return agent_id
        raise


def wait_for_agent_ready(bedrock_agent_client, agent_id):
    """Wait for the agent to be in a ready state."""
    while True:
        response = bedrock_agent_client.get_agent(agentId=agent_id)
        status = response["agent"]["agentStatus"]
        print(f"  Agent status: {status}")

        if status in ("NOT_PREPARED", "PREPARED", "FAILED"):
            return status

        time.sleep(3)


def main():
    iam_client = boto3.client("iam")
    bedrock_agent_client = boto3.client("bedrock-agent")

    print("=" * 60)
    print("Step 2: Creating Bedrock Agent")
    print("=" * 60)

    # Create the IAM role for the agent
    role_arn = create_agent_role(iam_client)

    # Create the agent
    agent_id = create_agent(bedrock_agent_client, role_arn)

    # Wait for agent to be ready
    status = wait_for_agent_ready(bedrock_agent_client, agent_id)

    print(f"\nAgent '{AGENT_NAME}' created with ID: {agent_id}")
    print(f"Final status: {status}")
    print("\nNext: Run 03_add_action_group.py to add action groups")


if __name__ == "__main__":
    main()
