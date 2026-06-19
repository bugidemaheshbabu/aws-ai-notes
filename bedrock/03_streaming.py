# 03_streaming.py
# Amazon Bedrock - Streaming Responses with ConverseStream
# Streams tokens in real-time as the model generates them

import boto3
from botocore.exceptions import ClientError


def stream_conversation(bedrock_client, model_id, messages, system_prompts=None):
    """
    Sends messages and streams the response using ConverseStream.
    """
    params = {
        "modelId": model_id,
        "messages": messages,
        "inferenceConfig": {"temperature": 0.7, "maxTokens": 1024},
    }
    if system_prompts:
        params["system"] = system_prompts

    response = bedrock_client.converse_stream(**params)

    # Process the stream events
    full_response = ""
    for event in response["stream"]:
        if "messageStart" in event:
            print(f"\nRole: {event['messageStart']['role']}")
            print("Response: ", end="")

        elif "contentBlockDelta" in event:
            delta = event["contentBlockDelta"]["delta"]
            if "text" in delta:
                text = delta["text"]
                print(text, end="", flush=True)
                full_response += text

        elif "messageStop" in event:
            print(f"\n\nStop reason: {event['messageStop']['stopReason']}")

        elif "metadata" in event:
            metadata = event["metadata"]
            usage = metadata.get("usage", {})
            print(f"Input tokens:  {usage.get('inputTokens', 'N/A')}")
            print(f"Output tokens: {usage.get('outputTokens', 'N/A')}")
            print(f"Latency:       {metadata.get('metrics', {}).get('latencyMs', 'N/A')}ms")

    return full_response


def main():
    model_id = "anthropic.claude-sonnet-4-20250514"

    system_prompts = [
        {"text": "You are a helpful assistant that explains technical concepts clearly and concisely."}
    ]

    messages = [
        {
            "role": "user",
            "content": [{"text": "Explain how Amazon Bedrock works in 3 bullet points."}]
        }
    ]

    try:
        bedrock_client = boto3.client(service_name="bedrock-runtime")
        print("Streaming response from Bedrock...\n")
        stream_conversation(bedrock_client, model_id, messages, system_prompts)

    except ClientError as err:
        print(f"Error: {err.response['Error']['Message']}")


if __name__ == "__main__":
    main()
