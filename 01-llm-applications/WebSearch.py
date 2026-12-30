from openai import OpenAI  

client = OpenAI(api_key="")

response = client.responses.create(
    model="gpt-5.4-mini",
    tools=[{"type":"web_search"}],      
    input="what openai models are currently available",
    include=["web_search_call.action.sources"]
)

print(response.output_text)

print(response.output)

for item in response.output:
    if item.type == "web_search_call":
        print("Web search results:")
        for source in item.action.sources:
            print(source.url)
 