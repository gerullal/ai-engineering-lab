from openai import OpenAI
import re

client = OpenAI(api_key="")

class Agent:
    def __init__(self, system=""):
        self.system = system
        self.messages = []
        if self.system:
            self.messages.append({"role":"system", "content":system})


    def __call__(self, message):
        self.messages.append({"role":"user", "content":message})
        result=self.execute()
        self.messages.append({"role":"assistant", "content":result})
        return result

    def execute(self):
        completion= client.responses.create(
            model="gpt-5.4-mini",
            temperature=0,
            input=self.messages       
        )

        return completion.output

prompt="""
You run in a loop of Thought, Action, PAUSE, Observation. At the end of the loop you output an Answer.
Your available actions are:
    get_fruit_price:
    returns the proce of the fruit given its name

    calculate_total_price
    returns the total price based on quantity and proce of a fruit

    Example session:
    Question: What is the price of a banana?
    Thought: Get the price of a banana
    Action: get_fruit_price: banana
    PAUSE
    Observation: The proce of a banana is 1.2    

"""

fruit_prices = {
    "apple": 1.5,
    "banana": 1.2,
    "orange": 1.3,
    "grape": 2.0
}

def get_fruit_price(fruit):
    if fruit in fruit_prices:
        return f"The price of a {fruit} is ${fruit_prices[fruit]}"

def calculate_total_price(fruit):
    total = fruit_prices[fruit]
    return f"The total price is ${total}"


known_actions = {
    "get_fruit_price": get_fruit_price
}

action_re = re.compile(r'^Action: (\w+): (.*)$')    

def query(question):
    bot = Agent(prompt)
    result = bot(question)
    print(result[0].content[0].text)
    actions = [
        action_re.match(a)
        for a in result[0].content[0].text.split('\n')
        if action_re.match(a)
    ]
    if actions:
        action, action_input = actions[0].groups()
        print(f"Running Action: {action} {action_input}")
        observation = known_actions[action](action_input.strip())
        print("Observation:", observation)

    
query("what is the price of a grape?")