from mcp.server import MCPServer
import requests

mcp = MCPServer("Currency Converter")

@mcp.tool()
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



if __name__ == "__main__":
    mcp.run(transport="stdio")