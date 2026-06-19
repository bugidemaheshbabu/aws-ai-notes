# 05_tool_use.py
# Amazon Bedrock - Tool Use / Function Calling
# Demonstrates how models can call external tools/functions to get real data

import json
import boto3
from botocore.exceptions import ClientError


# Define the tools the model can use
TOOL_CONFIG = {
    "tools": [
        {
            "toolSpec": {
                "name": "get_weather",
                "description": "Get the current weather for a given location.",
                "inputSchema": {
                    "json": {
                        "type": "object",
                        "properties": {
                            "location": {
                                "type": "string",
                                "description": "The city and state/country, e.g. 'San Francisco, CA' or 'London, UK'"
                            },
                            "unit": {
                                "type": "string",
                                "enum": ["celsius", "fahrenheit"],
                                "description": "Temperature unit"
                            }
                        },
                        "required": ["location"]
                    }
                }
            }
        },
        {
            "toolSpec": {
                "name": "get_stock_price",
                "description": "Get the current stock price for a given ticker symbol.",
                "inputSchema": {
                    "json": {
                        "type": "object",
                        "properties": {
                            "ticker": {
                                "type": "string",
                                "description": "The stock ticker symbol, e.g. 'AMZN', 'GOOGL'"
                            }
                        },
                        "required": ["ticker"]
                    }
                }
            }
        }
    ]
}


def execute_tool(tool_name, tool_input):
    """
    Execute a tool and return the result.
    In a real application, these would call actual APIs.
    """
    if tool_name == "get_weather":
        # Simulated weather data
        location = tool_input.get("location", "Unknown")
        unit = tool_input.get("unit", "celsius")
        temp = 22 if unit == "celsius" else 72
        return {
            "location": location,
            "temperature": temp,
            "unit": unit,
            "condition": "Partly cloudy",
            "humidity": "65%"
        }

    elif tool_name == "get_stock_price":
        # Simulated stock data
        ticker = tool_input.get("ticker", "UNKNOWN")
        prices = {"AMZN": 185.50, "GOOGL": 175.20, "MSFT": 420.30, "AAPL": 195.80}
        return {
            "ticker": ticker,
            "price": prices.get(ticker, 100.00),
            "currency": "USD",
            "change": "+1.25%"
        }

    return {"error": f"Unknown tool: {tool_name}"}


def run_tool_use_conversation(bedrock_client, model_id, user_message):
    """
    Run a conversation with tool use.
    The model will decide which tools to call based on the user's request.
    """
    messages = [
        {"role": "user", "content": [{"text": user_message}]}
    ]

    system_prompts = [
        {"text": "You are a helpful assistant with access to weather and stock price tools. Use them when needed."}
    ]

    print(f"\nUser: {user_message}")
    print("-" * 50)

    # Step 1: Send the initial request with tool definitions
    response = bedrock_client.converse(
        modelId=model_id,
        messages=messages,
        system=system_prompts,
        toolConfig=TOOL_CONFIG,
        inferenceConfig={"temperature": 0.0, "maxTokens": 1024}
    )

    # Step 2: Check if the model wants to use a tool
    stop_reason = response["stopReason"]

    while stop_reason == "tool_use":
        assistant_message = response["output"]["message"]
        messages.append(assistant_message)

        # Process each tool use request
        tool_results = []
        for content_block in assistant_message["content"]:
            if "toolUse" in content_block:
                tool_use = content_block["toolUse"]
                tool_name = tool_use["name"]
                tool_input = tool_use["input"]
                tool_use_id = tool_use["toolUseId"]

                print(f"\n  Tool called: {tool_name}")
                print(f"  Input: {json.dumps(tool_input, indent=2)}")

                # Execute the tool
                result = execute_tool(tool_name, tool_input)
                print(f"  Result: {json.dumps(result, indent=2)}")

                tool_results.append({
                    "toolResult": {
                        "toolUseId": tool_use_id,
                        "content": [{"json": result}]
                    }
                })

        # Step 3: Send the tool results back to the model
        messages.append({"role": "user", "content": tool_results})

        response = bedrock_client.converse(
            modelId=model_id,
            messages=messages,
            system=system_prompts,
            toolConfig=TOOL_CONFIG,
            inferenceConfig={"temperature": 0.0, "maxTokens": 1024}
        )

        stop_reason = response["stopReason"]

    # Step 4: Get the final response
    final_message = response["output"]["message"]
    final_text = final_message["content"][0]["text"]
    print(f"\nAssistant: {final_text}")
    print(f"\n  [Tokens: in={response['usage']['inputTokens']}, out={response['usage']['outputTokens']}]")


def main():
    model_id = "anthropic.claude-sonnet-4-20250514"

    try:
        bedrock_client = boto3.client(service_name="bedrock-runtime")

        # Example 1: Weather query
        print("\n" + "=" * 60)
        print("Example 1: Weather Query")
        print("=" * 60)
        run_tool_use_conversation(
            bedrock_client, model_id,
            "What's the weather like in London, UK?"
        )

        # Example 2: Stock price query
        print("\n" + "=" * 60)
        print("Example 2: Stock Price Query")
        print("=" * 60)
        run_tool_use_conversation(
            bedrock_client, model_id,
            "What's the current stock price of Amazon (AMZN)?"
        )

        # Example 3: Multiple tools
        print("\n" + "=" * 60)
        print("Example 3: Multiple Tools")
        print("=" * 60)
        run_tool_use_conversation(
            bedrock_client, model_id,
            "I'm planning to visit Seattle. What's the weather there? Also, how is Microsoft stock doing?"
        )

    except ClientError as err:
        print(f"Error: {err.response['Error']['Message']}")


if __name__ == "__main__":
    main()
