# 02_converse_api.py
# Amazon Bedrock - Converse API Example
# Uses the recommended Converse API for model-agnostic conversations

import logging
import boto3
from botocore.exceptions import ClientError

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")


def generate_conversation(bedrock_client, model_id, system_prompts, messages):
    """
    Sends messages to a model using the Converse API.
    """
    temperature = 0.5
    top_k = 200

    # Base inference parameters
    inference_config = {"temperature": temperature}
    # Additional model-specific parameters
    additional_model_fields = {"top_k": top_k}

    response = bedrock_client.converse(
        modelId=model_id,
        messages=messages,
        system=system_prompts,
        inferenceConfig=inference_config,
        additionalModelRequestFields=additional_model_fields
    )

    # Log token usage
    token_usage = response["usage"]
    logger.info("Input tokens:  %s", token_usage["inputTokens"])
    logger.info("Output tokens: %s", token_usage["outputTokens"])
    logger.info("Total tokens:  %s", token_usage["totalTokens"])
    logger.info("Stop reason:   %s", response["stopReason"])

    return response


def main():
    model_id = "anthropic.claude-sonnet-4-20250514"

    # System prompt defines the persona/behavior
    system_prompts = [
        {
            "text": (
                "You are an app that creates playlists for a radio station "
                "that plays rock and pop music. Only return song names and the artist."
            )
        }
    ]

    # First user message
    message_1 = {
        "role": "user",
        "content": [{"text": "Create a list of 3 pop songs."}]
    }

    # Second user message (continues the conversation)
    message_2 = {
        "role": "user",
        "content": [{"text": "Make sure the songs are by artists from the United Kingdom."}]
    }

    messages = []

    try:
        bedrock_client = boto3.client(service_name="bedrock-runtime")

        # --- Turn 1 ---
        messages.append(message_1)
        response = generate_conversation(bedrock_client, model_id, system_prompts, messages)

        # Add the assistant's response to maintain conversation context
        output_message = response["output"]["message"]
        messages.append(output_message)

        # --- Turn 2 ---
        messages.append(message_2)
        response = generate_conversation(bedrock_client, model_id, system_prompts, messages)

        output_message = response["output"]["message"]
        messages.append(output_message)

        # Print the full conversation
        print("\n===== Full Conversation =====\n")
        for message in messages:
            role = message["role"].upper()
            for content in message["content"]:
                print(f"{role}: {content['text']}\n")

    except ClientError as err:
        message = err.response["Error"]["Message"]
        logger.error("A client error occurred: %s", message)
        print(f"A client error occurred: {message}")
    else:
        print(f"Finished generating text with model {model_id}.")


if __name__ == "__main__":
    main()
