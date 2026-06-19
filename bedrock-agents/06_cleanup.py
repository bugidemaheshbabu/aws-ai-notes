# 06_cleanup.py
# Bedrock Agents – Step 6: Clean Up Resources
# Deletes all resources created in this tutorial to avoid charges.

import boto3
from botocore.exceptions import ClientError

AGENT_NAME = "DateTimeAssistant"
LAMBDA_FUNCTION_NAME = "bedrock-agent-datetime-handler"
LAMBDA_ROLE_NAME = "bedrock-agent-lambda-role"
AGENT_ROLE_NAME = "AmazonBedrockAgentRole-DateTimeAssistant"
KB_ROLE_NAME = "AmazonBedrockKBRole-DateTime"
S3_BUCKET_PREFIX = "bedrock-kb-datetime"


def delete_agent(bedrock_agent_client):
    """Delete the Bedrock Agent and its aliases."""
    try:
        agents = bedrock_agent_client.list_agents()
        for agent in agents["agentSummaries"]:
            if agent["agentName"] == AGENT_NAME:
                agent_id = agent["agentId"]

                # Delete aliases first
                aliases = bedrock_agent_client.list_agent_aliases(agentId=agent_id)
                for alias in aliases.get("agentAliasSummaries", []):
                    if alias["agentAliasName"] != "TSTALIASID":
                        bedrock_agent_client.delete_agent_alias(
                            agentId=agent_id,
                            agentAliasId=alias["agentAliasId"]
                        )
                        print(f"  Deleted alias: {alias['agentAliasName']}")

                # Delete the agent
                bedrock_agent_client.delete_agent(agentId=agent_id)
                print(f"Deleted agent: {AGENT_NAME} ({agent_id})")
                return
        print(f"Agent '{AGENT_NAME}' not found (already deleted?)")
    except ClientError as err:
        print(f"Error deleting agent: {err}")


def delete_lambda(lambda_client):
    """Delete the Lambda function."""
    try:
        lambda_client.delete_function(FunctionName=LAMBDA_FUNCTION_NAME)
        print(f"Deleted Lambda: {LAMBDA_FUNCTION_NAME}")
    except lambda_client.exceptions.ResourceNotFoundException:
        print(f"Lambda '{LAMBDA_FUNCTION_NAME}' not found")
    except ClientError as err:
        print(f"Error deleting Lambda: {err}")


def delete_iam_role(iam_client, role_name):
    """Delete an IAM role and its policies."""
    try:
        # Detach managed policies
        policies = iam_client.list_attached_role_policies(RoleName=role_name)
        for policy in policies["AttachedPolicies"]:
            iam_client.detach_role_policy(
                RoleName=role_name,
                PolicyArn=policy["PolicyArn"]
            )

        # Delete inline policies
        inline = iam_client.list_role_policies(RoleName=role_name)
        for policy_name in inline["PolicyNames"]:
            iam_client.delete_role_policy(
                RoleName=role_name,
                PolicyName=policy_name
            )

        # Delete the role
        iam_client.delete_role(RoleName=role_name)
        print(f"Deleted IAM role: {role_name}")
    except iam_client.exceptions.NoSuchEntityException:
        print(f"IAM role '{role_name}' not found")
    except ClientError as err:
        print(f"Error deleting role {role_name}: {err}")


def delete_s3_bucket(s3_client, account_id):
    """Delete the S3 bucket and its contents."""
    bucket_name = f"{S3_BUCKET_PREFIX}-{account_id}"
    try:
        # Delete all objects first
        response = s3_client.list_objects_v2(Bucket=bucket_name)
        for obj in response.get("Contents", []):
            s3_client.delete_object(Bucket=bucket_name, Key=obj["Key"])
            print(f"  Deleted: s3://{bucket_name}/{obj['Key']}")

        # Delete the bucket
        s3_client.delete_bucket(Bucket=bucket_name)
        print(f"Deleted S3 bucket: {bucket_name}")
    except s3_client.exceptions.NoSuchBucket:
        print(f"S3 bucket '{bucket_name}' not found")
    except ClientError as err:
        print(f"Error deleting bucket: {err}")


def main():
    iam_client = boto3.client("iam")
    lambda_client = boto3.client("lambda")
    s3_client = boto3.client("s3")
    bedrock_agent_client = boto3.client("bedrock-agent")
    sts_client = boto3.client("sts")
    account_id = sts_client.get_caller_identity()["Account"]

    print("=" * 60)
    print("Step 6: Cleaning Up All Resources")
    print("=" * 60)

    confirm = input("Delete ALL resources? (yes/no): ").strip().lower()
    if confirm != "yes":
        print("Aborted.")
        return

    print("\n--- Deleting Bedrock Agent ---")
    delete_agent(bedrock_agent_client)

    print("\n--- Deleting Lambda Function ---")
    delete_lambda(lambda_client)

    print("\n--- Deleting IAM Roles ---")
    delete_iam_role(iam_client, LAMBDA_ROLE_NAME)
    delete_iam_role(iam_client, AGENT_ROLE_NAME)
    delete_iam_role(iam_client, KB_ROLE_NAME)

    print("\n--- Deleting S3 Bucket ---")
    delete_s3_bucket(s3_client, account_id)

    print("\nCleanup complete!")


if __name__ == "__main__":
    main()
