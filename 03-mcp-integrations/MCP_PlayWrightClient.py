import asyncio
from xmlrpc import server
from mcp import Client, StdioServerParameters

async def main():
    server = StdioServerParameters( 
        command = "npx",
        args=[
            "-y",
            "@playwright/mcp@latest",
            "--cdp-endpoint=chrome"
        ]
    )


    async with Client(server) as client:
        print("CONNECTED TO PLAYWRIGHT MCP!")

        tools = await client.list_tools()
        
        print("AVAILABLE TOOLS:")
        for tool in tools.tools:
            print(f"- {tool.name}")   

        print("NAVIGATING TO PYTHON.ORG...")
        result = await client.call_tool("browser_navigate", 
                                        arguments={"url": "https://www.python.org"})
        print("\nBROWSER RESPONSE:")

        for content in result.content:
            if content.type == "text":
                print(content.text)

        print("\nPAGE SNAPSHOT:")

        snapshot = await client.call_tool("browser_snapshot",
                                          arguments={})

        for content in snapshot.content:
            if content.type == "text":
                print(content.text)


if __name__ == "__main__":
    asyncio.run(main())
        