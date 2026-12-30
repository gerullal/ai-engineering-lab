from openai import OpenAI  

client = OpenAI(api_key="")

sys_Prompt= "You are a helpful teacher who provides concise, personalized answers."
latest_response_id = None

while True:
    user_input = input("You: ").strip()
    if user_input.lower() == "exit":
        break

    response = client.responses.create(
        model="gpt-5.4-mini",
        instructions=sys_Prompt,
        input=user_input,
        previous_response_id=latest_response_id,
    )

    latest_response_id = response.id
    print(f"Assistant: {response.output_text}\n")   