# 01_create_lambda.py
# Bedrock Agents – Step 1: Create a Lambda Function
# This Lambda function serves as the backend for the agent's action group.
# When the agent decides to take an action, it invokes this Lambda.

import json
import boto3
import zipfile
import io
from botocore.exceptions import ClientError

LAMBDA_FUNCTION_NAME = "bedrock-agent-datetime-handler"
LAMBDA_ROLE_NAME = "bedrock-agent-lambda-role"


def get_lambda_code():
    """
    Returns the Lambda function code as a zip bytes object.
    This function handles date/time queries from the agent.
    """
    lambda_code = '''
import json
from datetime import datetime, timezone

def lambda_handler(event, context):
    """
    Lambda handler invoked by Amazon Bedrock Agent.
    The event contains:
    - actionGroup: Name of the action group
    - apiPath: The API path being called
    - httpMethod: GET/POST etc.
    - parameters: List of {name, type, value} dicts
    """
    action = event.get("actionGroup", "")
    api_path = event.get("apiPath", "")

    if api_path == "/get-current-time":
        now = datetime.now(timezone.utc)
        result = {
            "date": now.strftime("%Y-%m-%d"),
            "time": now.strftime("%H:%M:%S UTC"),
            "day_of_week": now.strftime("%A"),
            "timestamp": now.isoformat()
        }
    elif api_path == "/get-date-diff":
        params = {p["name"]: p["value"] for p in event.get("parameters", [])}
        date1 = datetime.strptime(params.get("date1", ""), "%Y-%m-%d")
        date2 = datetime.strptime(params.get("date2", ""), "%Y-%m-%d")
        diff = abs((date2 - date1).days)
        result = {"days_difference": diff, "date1": str(date1.date()), "date2": str(date2.date())}
    else:
        result = {"error": f"Unknown API path: {api_path}"}

    # Bedrock Agent expects this response format
    return {
        "messageVersion": "1.0",
        "response": {
            "actionGroup": action,
            "apiPath": api_path,
            "httpMethod": event.get("httpMethod", "GET"),
            "httpStatusCode": 200,
            "responseBody": {
                "application/json": {
                    "body": json.dumps(result)
                }
            }
        }
    }
'''

    # Package as a zip file (Lambda deployment format)
    zip_buffer = io.BytesIO()
    with zipfile.ZipFile(zip_buffer, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("lambda_function.py", lambda_code)
    zip_buffer.seek(0)
    return zip_buffer.read()


def create_lambda_role(iam_client):
    """Create an IAM role for the Lambda function."""
    trust_policy = {
        "Version": "2012-10-17",
        "Statement": [
            {
                "Effect": "Allow",
                "Principal": {"Service": "lambda.amazonaws.com"},
                "Action": "sts:AssumeRole"
            }
        ]
    }

    try:
        response = iam_client.create_role(
            RoleName=LAMBDA_ROLE_NAME,
            AssumeRolePolicyDocument=json.dumps(trust_policy),
            Description="Role for Bedrock Agent Lambda function"
        )
        role_arn = response["Role"]["Arn"]

        # Attach basic execution policy
        iam_client.attach_role_policy(
            RoleName=LAMBDA_ROLE_NAME,
            PolicyArn="arn:aws:iam::aws:policy/service-role/AWSLambdaBasicExecutionRole"
        )

        print(f"Created IAM role: {LAMBDA_ROLE_NAME}")
        print(f"Role ARN: {role_arn}")

        # Wait for role to propagate
        import time
        print("Waiting 10s for IAM role propagation...")
        time.sleep(10)

        return role_arn
    except iam_client.exceptions.EntityAlreadyExistsException:
        response = iam_client.get_role(RoleName=LAMBDA_ROLE_NAME)
        role_arn = response["Role"]["Arn"]
        print(f"Role already exists: {role_arn}")
        return role_arn


def create_lambda_function(lambda_client, role_arn):
    """Create the Lambda function."""
    try:
        response = lambda_client.create_function(
            FunctionName=LAMBDA_FUNCTION_NAME,
            Runtime="python3.12",
            Role=role_arn,
            Handler="lambda_function.lambda_handler",
            Code={"ZipFile": get_lambda_code()},
            Description="Handles date/time queries for Bedrock Agent",
            Timeout=30,
            MemorySize=128
        )

        function_arn = response["FunctionArn"]
        print(f"Created Lambda function: {LAMBDA_FUNCTION_NAME}")
        print(f"Function ARN: {function_arn}")
        return function_arn

    except lambda_client.exceptions.ResourceConflictException:
        # Function already exists, update it
        lambda_client.update_function_code(
            FunctionName=LAMBDA_FUNCTION_NAME,
            ZipFile=get_lambda_code()
        )
        response = lambda_client.get_function(FunctionName=LAMBDA_FUNCTION_NAME)
        function_arn = response["Configuration"]["FunctionArn"]
        print(f"Updated existing Lambda function: {function_arn}")
        return function_arn


def add_bedrock_permission(lambda_client, function_arn):
    """Allow Bedrock to invoke this Lambda function."""
    try:
        lambda_client.add_permission(
            FunctionName=LAMBDA_FUNCTION_NAME,
            StatementId="AllowBedrockInvoke",
            Action="lambda:InvokeFunction",
            Principal="bedrock.amazonaws.com"
        )
        print("Added Bedrock invocation permission to Lambda")
    except lambda_client.exceptions.ResourceConflictException:
        print("Bedrock permission already exists")


def main():
    iam_client = boto3.client("iam")
    lambda_client = boto3.client("lambda")

    print("=" * 60)
    print("Step 1: Creating Lambda Function for Bedrock Agent")
    print("=" * 60)

    # Create IAM role
    role_arn = create_lambda_role(iam_client)

    # Create Lambda function
    function_arn = create_lambda_function(lambda_client, role_arn)

    # Add Bedrock permission
    add_bedrock_permission(lambda_client, function_arn)

    print(f"\nLambda function ready: {function_arn}")
    print("Next: Run 02_create_agent.py to create the Bedrock Agent")


if __name__ == "__main__":
    main()
