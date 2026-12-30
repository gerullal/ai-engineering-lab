import json
import requests
from openai import OpenAI 

def convert_currency(amount, from_currency, to_currency):
    url = f"https://api.frankfurter.dev/v1/latest?base={from_currency}&symbols={to_currency}"

    try:
        response = requests.get(url)
        response.raise_for_status()  # Raise an error for bad responses
        data = response.json()
        rate = data['rates'].get(to_currency)
        if rate is None:
            raise ValueError("Currency rate not found") 
        
        converted_amount = amount * rate
        return f"{amount} {from_currency} = {converted_amount:.2f} {to_currency} (Rate: {rate})"

    except requests.exceptions.RequestException as e: 
        return f"Error fetching currency data: {str(e)}"  


tools=[
    {
        "type": "function",
        "name": "convert_currency",
        "description": "Convert an amount from one currency to another using real-time exchange rates.",
        "parameters": {
            "type": "object",
            "properties": {
                "amount": {
                    "type": "number",
                    "description": "The amount of money to convert"
                },
                "from_currency": {
                    "type": "string",
                    "description": "The currency code (e.g., 'USD, 'EUR')"
                },
                "to_currency": {
                    "type": "string",
                    "description": "The target currency code (e.g., 'USD, 'EUR')"
                }
            },
            "required": ["amount", "from_currency", "to_currency"],
            "additionalProperties": False
        }
    }
]


  

client = OpenAI(api_key="")

messages=[{"role": "user", "content": "can you convert currencies with live excange rates?"}]

response = client.responses.create(
    model="gpt-5.4-mini",   
    input=messages,
    tools=tools,
)

messages = messages + response.output

for item in response.output:
    if item.type == "function_call":
        if item.name == "convert_currency":
            currency_result = convert_currency(**json.loads(item.arguments))

            messages.append({
                "type": "function_call_output",
                "call_id": item.call_id,
                "output": json.dumps({"convert_currency": currency_result })
            })  

response = client.responses.create(
    model="gpt-5.4-mini",
    instructions="Respond to the user input using the tool output.",
    tools=tools,
    input=messages, 
)


print(response.output_text)

