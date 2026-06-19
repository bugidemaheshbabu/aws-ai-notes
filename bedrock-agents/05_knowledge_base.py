# 05_knowledge_base.py
# Bedrock Agents – Step 5: Knowledge Bases (RAG)
# Creates a knowledge base and associates it with the agent.
# A Knowledge Base enables the agent to query your data for context.

import json
import time
import boto3
from botocore.exceptions import ClientError

AGENT_NAME = "DateTimeAssistant"
KB_NAME = "DateTimeKnowledgeBase"
KB_ROLE_NAME = "AmazonBedrockKBRole-DateTime"
S3_BUCKET_PREFIX = "bedrock-kb-datetime"
EMBEDDING_MODEL = "amazon.titan-embed-text-v2:0"


def create_kb_role(iam_client, account_id, region):
    """Create IAM role for the knowledge base."""
    trust_policy = {
        "Version": "2012-10-17",
        "Statement": [
            {
                "Effect": "Allow",
                "Principal": {"Service": "bedrock.amazonaws.com"},
                "Action": "sts:AssumeRole",
                "Condition": {
                    "StringEquals": {"aws:SourceAccount": account_id}
                }
            }
        ]
    }

    kb_policy = {
        "Version": "2012-10-17",
        "Statement": [
            {
                "Effect": "Allow",
                "Action": ["bedrock:InvokeModel"],
                "Resource": f"arn:aws:bedrock:{region}::foundation-model/{EMBEDDING_MODEL}"
            },
            {
                "Effect": "Allow",
                "Action": ["s3:GetObject", "s3:ListBucket"],
                "Resource": [
                    f"arn:aws:s3:::{S3_BUCKET_PREFIX}-{account_id}",
                    f"arn:aws:s3:::{S3_BUCKET_PREFIX}-{account_id}/*"
                ]
            }
        ]
    }

    try:
        response = iam_client.create_role(
            RoleName=KB_ROLE_NAME,
            AssumeRolePolicyDocument=json.dumps(trust_policy),
            Description="Role for Bedrock Knowledge Base"
        )
        role_arn = response["Role"]["Arn"]

        iam_client.put_role_policy(
            RoleName=KB_ROLE_NAME,
            PolicyName="BedrockKBPolicy",
            PolicyDocument=json.dumps(kb_policy)
        )

        print(f"Created KB role: {role_arn}")
        time.sleep(10)
        return role_arn

    except iam_client.exceptions.EntityAlreadyExistsException:
        response = iam_client.get_role(RoleName=KB_ROLE_NAME)
        print(f"KB role already exists: {response['Role']['Arn']}")
        return response["Role"]["Arn"]


def create_s3_bucket_with_data(s3_client, account_id, region):
    """Create S3 bucket and upload sample documents for the knowledge base."""
    bucket_name = f"{S3_BUCKET_PREFIX}-{account_id}"

    try:
        if region == "us-east-1":
            s3_client.create_bucket(Bucket=bucket_name)
        else:
            s3_client.create_bucket(
                Bucket=bucket_name,
                CreateBucketConfiguration={"LocationConstraint": region}
            )
        print(f"Created S3 bucket: {bucket_name}")
    except (s3_client.exceptions.BucketAlreadyExists,
            s3_client.exceptions.BucketAlreadyOwnedByYou):
        print(f"Bucket already exists: {bucket_name}")

    # Upload sample documents
    documents = {
        "timezones.txt": (
            "Time Zone Information\n\n"
            "UTC (Coordinated Universal Time) is the primary time standard.\n"
            "EST (Eastern Standard Time) is UTC-5.\n"
            "PST (Pacific Standard Time) is UTC-8.\n"
            "CET (Central European Time) is UTC+1.\n"
            "JST (Japan Standard Time) is UTC+9.\n"
            "IST (India Standard Time) is UTC+5:30.\n"
        ),
        "calendar-facts.txt": (
            "Calendar Facts\n\n"
            "A leap year occurs every 4 years, except centuries not divisible by 400.\n"
            "The Gregorian calendar was introduced in 1582.\n"
            "There are 365.2425 days in a Gregorian year on average.\n"
            "ISO 8601 is the international standard for date/time representation.\n"
            "ISO weeks start on Monday. Week 1 contains the first Thursday of the year.\n"
        ),
        "date-formats.txt": (
            "Common Date Formats\n\n"
            "ISO 8601: YYYY-MM-DD (e.g., 2025-03-15)\n"
            "US format: MM/DD/YYYY (e.g., 03/15/2025)\n"
            "European format: DD/MM/YYYY (e.g., 15/03/2025)\n"
            "Unix timestamp: seconds since 1970-01-01 00:00:00 UTC\n"
        )
    }

    for filename, content in documents.items():
        s3_client.put_object(
            Bucket=bucket_name,
            Key=f"documents/{filename}",
            Body=content.encode("utf-8")
        )
        print(f"  Uploaded: documents/{filename}")

    return bucket_name


def create_knowledge_base(bedrock_agent_client, role_arn, bucket_name):
    """
    Create a Bedrock Knowledge Base.
    Note: This requires an OpenSearch Serverless collection or similar vector store.
    For simplicity, this example shows the S3 data source configuration.
    """
    print("\n--- Knowledge Base Configuration ---")
    print(f"Name: {KB_NAME}")
    print(f"Embedding model: {EMBEDDING_MODEL}")
    print(f"Data source: s3://{bucket_name}/documents/")
    print(f"Role: {role_arn}")

    print("""
  To create a full Knowledge Base, you also need a vector store:
  
  Option 1: OpenSearch Serverless (recommended)
    - Create a collection in the OpenSearch Serverless console
    - Use it as the storage configuration
  
  Option 2: Amazon Aurora PostgreSQL with pgvector
  
  Option 3: Pinecone, Redis Enterprise, or MongoDB Atlas

  The easiest way to create a Knowledge Base is via the AWS Console:
  1. Go to Amazon Bedrock → Knowledge Bases → Create
  2. Select your S3 data source
  3. Choose an embedding model
  4. Let AWS create the vector store for you (Quick create)
  5. Note the Knowledge Base ID for the next step
    """)

    return None  # Return KB ID when created via console


def associate_kb_with_agent(bedrock_agent_client, agent_id, kb_id):
    """Associate a knowledge base with the agent."""
    if not kb_id:
        print("Skipping KB association (no KB ID provided)")
        return

    response = bedrock_agent_client.associate_agent_knowledge_base(
        agentId=agent_id,
        agentVersion="DRAFT",
        knowledgeBaseId=kb_id,
        description="Knowledge base with timezone, calendar, and date format information",
        knowledgeBaseState="ENABLED"
    )

    print(f"Associated KB '{kb_id}' with agent '{agent_id}'")

    # Re-prepare the agent
    bedrock_agent_client.prepare_agent(agentId=agent_id)
    print("Agent re-prepared with knowledge base")


def find_agent_id(bedrock_agent_client):
    """Find the agent ID by name."""
    agents = bedrock_agent_client.list_agents()
    for agent in agents["agentSummaries"]:
        if agent["agentName"] == AGENT_NAME:
            return agent["agentId"]
    raise ValueError(f"Agent '{AGENT_NAME}' not found.")


def main():
    sts_client = boto3.client("sts")
    iam_client = boto3.client("iam")
    s3_client = boto3.client("s3")
    bedrock_agent_client = boto3.client("bedrock-agent")

    account_id = sts_client.get_caller_identity()["Account"]
    region = boto3.session.Session().region_name

    print("=" * 60)
    print("Step 5: Knowledge Base (RAG) for Bedrock Agent")
    print("=" * 60)

    # Create KB role
    role_arn = create_kb_role(iam_client, account_id, region)

    # Create S3 bucket with documents
    bucket_name = create_s3_bucket_with_data(s3_client, account_id, region)

    # Show KB creation instructions
    kb_id = create_knowledge_base(bedrock_agent_client, role_arn, bucket_name)

    # Associate with agent (if KB was created)
    agent_id = find_agent_id(bedrock_agent_client)
    associate_kb_with_agent(bedrock_agent_client, agent_id, kb_id)

    print("\nKnowledge Base setup complete.")
    print("After creating the KB in the console, run:")
    print("  associate_kb_with_agent(client, agent_id, 'YOUR_KB_ID')")


if __name__ == "__main__":
    main()
