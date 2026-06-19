# 01_first_prompt.py
# Amazon Bedrock - Your First Prompt
# Sends a basic inference request using the Anthropic Messages API via Bedrock

import anthropic


def main():
    # Create an Anthropic client (uses ANTHROPIC_API_KEY and ANTHROPIC_BASE_URL env vars)
    client = anthropic.Anthropic()

    # Send a simple message to Claude on Bedrock
    response = client.messages.create(
        model="anthropic.claude-sonnet-4-20250514",
        max_tokens=1024,
        messages=[
            {
                "role": "user",
                "content": "Can you explain the features of Amazon Bedrock?"
            }
        ]
    )

    # Print the response
    print("Response:")
    print(response.content[0].text)
    print(f"\nModel: {response.model}")
    print(f"Stop reason: {response.stop_reason}")
    print(f"Input tokens: {response.usage.input_tokens}")
    print(f"Output tokens: {response.usage.output_tokens}")


if __name__ == "__main__":
    main()
