from openai import OpenAI  

client = OpenAI(api_key="")

response = client.responses.create(
    model="gpt-5.4-mini",
    instructions="You are an OpenAI assistant that helps with information and answers questions.",        
    input="what models are currently available",
    reasoning={"effort": "none"},
)

print(response)
print(response.output_text) 