import asyncio
import os
import json
from pyexpat.errors import messages
import requests
from openai import AsyncOpenAI
from mcp import Client, StdioServerParameters


async def main():
    openai_client = AsyncOpenAI(api_key="")
    server = StdioServerParameters(command = "npx", args=["-y", "@playwright/mcp@latest", "--cdp-endpoint=chrome"])

    async with Client(server) as mcp_client:
        print("CONNECTED TO PLAYWRIGHT MCP!")

        mcp_tools = await mcp_client.list_tools()
        openai_tools = []

        for tool in mcp_tools.tools:
            openai_tools.append({"type":"function", "name": tool.name, "description": tool.description or "", "parameters": tool.input_schema})

        latest_response_id = None
        messages=[]
        tool_outputs=[]

        while True:
            user_input = input("You: ").strip()
            if user_input.lower() == "exit":
                break

            messages.append({"role": "user", "content": user_input})

            response = await openai_client.responses.create(
                model="gpt-5.4-mini",
                instructions="You are a web research assitant. Use browser tolools when necessary",
                input=messages,
                tools=openai_tools,
            )

            messages = messages + response.output

            while True:
                function_calls = [ item for item in response.output if item.type == "function_call" ]
                if not function_calls:
                    print(response.output_text)
                    break
                for call in function_calls:
                    print(f"\nLLM requested:  + {call.name}")
                    arguments = json.loads(call.arguments)
                    print("Arguments:", arguments)
                    result= await asyncio.wait_for(mcp_client.call_tool(call.name, arguments=arguments), timeout=90000)
                    tool_result = "\n".join(content.text for content in result.content if content.type=="text")
                    print("Tools results received")

                    messages.append({
                    "type": "function_call_output",
                    "call_id": call.call_id,
                    "output": tool_result })
                
                response = await openai_client.responses.create(
                    model="gpt-5.4-mini",
                    #previous_response_id=response.id,
                    instructions="Continue the investigation using the tool results.",
                    input=messages,
                    tools=openai_tools,
                )
                messages = messages + response.output




if __name__ == "__main__":
    asyncio.run(main())


            

            
            

