from langchain.agents import create_agent
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool

import json
import requests


model = ChatOpenAI(
    api_key="",
    model="gpt-5.4-mini",
    temperature=0.1
)

@tool
def convert_currency(amount, from_currency, to_currency):

    """
    Convert an amount from one currency to another using real-time exchange rates.

    Args:
        amount: The amount of money to convert
        from_currency: The currency code (e.g., 'USD, 'EUR')
        to_currency: The target currency code (e.g., 'USD, 'EUR')

    Returns:
        A string with the converted amount and the exchange rate, or an error message if the conversion

    """
    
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


agent = create_agent(
    model=model,
    tools=[convert_currency]
)


def ask_agent(question:str):
    result= agent.invoke({
        "messages": [{"role":"user", "content":question}]
    })

    final_message = result["messages"][-1]
    print(final_message.content)



user_input = input("You: ").strip()
ask_agent(user_input)