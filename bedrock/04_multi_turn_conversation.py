# 04_multi_turn_conversation.py
# Amazon Bedrock - Multi-Turn Conversation
# Demonstrates maintaining conversation context across multiple turns

import boto3
from botocore.exceptions import ClientError


def send_message(bedrock_client, model_id, messages, system_prompts):
    """Send a message and return the response."""
    response = bedrock_client.converse(
        modelId=model_id,
        messages=messages,
        system=system_prompts,
        inferenceConfig={"temperature": 0.7, "maxTokens": 1024}
    )
    return response


def chat(bedrock_client, model_id, system_prompts):
    """Run an interactive multi-turn conversation."""
    messages = []

    print("===== Amazon Bedrock Chat =====")
    print("Type 'quit' to exit.\n")

    while True:
        user_input = input("You: ").strip()
        if user_input.lower() in ("quit", "exit", "q"):
            print("Goodbye!")
            break
        if not user_input:
            continue

        # Add user message
        messages.append({
            "role": "user",
            "content": [{"text": user_input}]
        })

        try:
            response = send_message(bedrock_client, model_id, messages, system_prompts)

            # Extract and display assistant response
            assistant_message = response["output"]["message"]
            assistant_text = assistant_message["content"][0]["text"]

            print(f"\nAssistant: {assistant_text}\n")

            # Add assistant response to conversation history
            messages.append(assistant_message)

            # Show token usage
            usage = response["usage"]
            print(f"  [tokens: in={usage['inputTokens']}, out={usage['outputTokens']}, total={usage['totalTokens']}]\n")

        except ClientError as err:
            print(f"Error: {err.response['Error']['Message']}")
            # Remove the failed user message
            messages.pop()


def main():
    model_id = "anthropic.claude-sonnet-4-20250514"

    system_prompts = [
        {
            "text": (
                "You are a knowledgeable AWS solutions architect. "
                "Help users understand AWS services and best practices. "
                "Keep responses concise but informative."
            )
        }
    ]

    try:
        bedrock_client = boto3.client(service_name="bedrock-runtime")
        chat(bedrock_client, model_id, system_prompts)

    except ClientError as err:
        print(f"Error: {err.response['Error']['Message']}")


if __name__ == "__main__":
    main()
