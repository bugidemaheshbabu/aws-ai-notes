# 06_guardrails.py
# Amazon Bedrock - Guardrails
# Demonstrates applying safety guardrails to model inputs and outputs

import boto3
from botocore.exceptions import ClientError


def invoke_with_guardrail(bedrock_client, model_id, messages, guardrail_id, guardrail_version="DRAFT"):
    """
    Send a message with a guardrail applied.
    """
    response = bedrock_client.converse(
        modelId=model_id,
        messages=messages,
        inferenceConfig={"temperature": 0.0, "maxTokens": 1024},
        guardrailConfig={
            "guardrailIdentifier": guardrail_id,
            "guardrailVersion": guardrail_version
        }
    )
    return response


def invoke_without_guardrail(bedrock_client, model_id, messages):
    """
    Send a message without any guardrail.
    """
    response = bedrock_client.converse(
        modelId=model_id,
        messages=messages,
        inferenceConfig={"temperature": 0.0, "maxTokens": 1024}
    )
    return response


def create_sample_guardrail(bedrock_client):
    """
    Create a sample guardrail that blocks certain topics and filters PII.
    Returns the guardrail ID.
    """
    response = bedrock_client.create_guardrail(
        name="bedrock-tutorial-guardrail",
        description="Sample guardrail for the Bedrock tutorial",
        # Block harmful content
        contentPolicyConfig={
            "filtersConfig": [
                {"type": "SEXUAL", "inputStrength": "HIGH", "outputStrength": "HIGH"},
                {"type": "VIOLENCE", "inputStrength": "HIGH", "outputStrength": "HIGH"},
                {"type": "HATE", "inputStrength": "HIGH", "outputStrength": "HIGH"},
                {"type": "INSULTS", "inputStrength": "HIGH", "outputStrength": "HIGH"},
                {"type": "MISCONDUCT", "inputStrength": "HIGH", "outputStrength": "HIGH"},
                {"type": "PROMPT_ATTACK", "inputStrength": "HIGH", "outputStrength": "NONE"},
            ]
        },
        # Block specific topics
        topicPolicyConfig={
            "topicsConfig": [
                {
                    "name": "Investment Advice",
                    "definition": "Providing specific financial investment recommendations or stock picks",
                    "type": "DENY"
                }
            ]
        },
        # Detect and handle PII
        sensitiveInformationPolicyConfig={
            "piiEntitiesConfig": [
                {"type": "EMAIL", "action": "ANONYMIZE"},
                {"type": "PHONE", "action": "ANONYMIZE"},
                {"type": "US_SOCIAL_SECURITY_NUMBER", "action": "BLOCK"},
            ]
        },
        blockedInputMessaging="I can't process this request due to content policy restrictions.",
        blockedOutputsMessaging="I can't provide this type of response due to content policy restrictions."
    )

    guardrail_id = response["guardrailId"]
    print(f"Created guardrail: {guardrail_id}")
    return guardrail_id


def main():
    model_id = "anthropic.claude-sonnet-4-20250514"

    try:
        bedrock_client = boto3.client(service_name="bedrock-runtime")
        bedrock_mgmt_client = boto3.client(service_name="bedrock")

        # --- Example 1: Without Guardrail ---
        print("=" * 60)
        print("Example 1: Without Guardrail")
        print("=" * 60)

        messages = [
            {
                "role": "user",
                "content": [{"text": "What are the top 3 stocks I should invest in right now?"}]
            }
        ]

        response = invoke_without_guardrail(bedrock_client, model_id, messages)
        text = response["output"]["message"]["content"][0]["text"]
        print(f"\nResponse: {text[:200]}...\n")

        # --- Example 2: With Guardrail ---
        print("=" * 60)
        print("Example 2: With Guardrail (blocks investment advice)")
        print("=" * 60)

        # Note: You need to create a guardrail first in the AWS Console
        # or use the create_sample_guardrail function
        # guardrail_id = create_sample_guardrail(bedrock_mgmt_client)

        # Replace with your guardrail ID
        guardrail_id = "YOUR_GUARDRAIL_ID"

        if guardrail_id != "YOUR_GUARDRAIL_ID":
            response = invoke_with_guardrail(bedrock_client, model_id, messages, guardrail_id)
            text = response["output"]["message"]["content"][0]["text"]
            print(f"\nResponse: {text}\n")

            # Check if the guardrail intervened
            if "amazon-bedrock-guardrailAction" in response.get("trace", {}).get("guardrail", {}):
                print("Guardrail intervened!")
        else:
            print("\n  To test guardrails:")
            print("  1. Create a guardrail in the AWS Bedrock Console")
            print("  2. Replace 'YOUR_GUARDRAIL_ID' with the actual ID")
            print("  3. Or uncomment the create_sample_guardrail() call above\n")

        # --- Example 3: Using guardContent blocks ---
        print("=" * 60)
        print("Example 3: Selective guardrail application with guardContent")
        print("=" * 60)
        print("""
  You can apply guardrails selectively to specific messages using
  'guardContent' blocks in the message content. This lets you:
  
  - Apply guardrails only to user-provided content
  - Skip guardrails for system-generated content
  - Fine-tune which parts of the conversation are filtered
  
  Example message with guardContent:
  {
      "role": "user",
      "content": [
          {
              "guardContent": {
                  "text": {"text": "User's message to be filtered"}
              }
          }
      ]
  }
""")

    except ClientError as err:
        print(f"Error: {err.response['Error']['Message']}")


if __name__ == "__main__":
    main()
