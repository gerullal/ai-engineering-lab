from mcp import Client, StdioServerParameters
import asyncio
import sys  

async def get_tools_from_mcp():

    server=StdioServerParameters(command=sys.executable, args=["MCP_server.py"])


    async with Client(server) as client:
        result = await client.list_tools()
        for tool in result.tools:
            print("Name:", tool.name)
            print("Description:", tool.description)
            print("Input Schema:", tool.input_schema)
            print("-----------------------------")



async def call_mcp_tool(tool_name:str, arguments:dict) -> str:
    server=StdioServerParameters(command=sys.executable, args=["MCP_server.py"])

    async with Client(server) as client:
        result = await client.call_tool(tool_name, arguments)
        return result.content[0].text


asyncio.run(get_tools_from_mcp())
print(asyncio.run(call_mcp_tool("convert_currency", {"amount": 50, "from_currency": "USD", "to_currency": "EUR"})))


