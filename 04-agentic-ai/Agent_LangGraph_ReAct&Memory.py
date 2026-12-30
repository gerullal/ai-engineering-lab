import os, getpass
from langgraph.graph import MessagesState

from IPython.display import display, Image
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.messages import SystemMessage
from langchain_openai import ChatOpenAI

from langgraph.graph import START, StateGraph, MessagesState
from langgraph.prebuilt import tools_condition, ToolNode
from langgraph.checkpoint.memory import MemorySaver

def add(a: int, b: int) -> int:
    """Adds a and b.

    Args:
        a: first int
        b: second int
    """
    return a + b

def multiply(a: int, b: int) -> int:
    """Multiplies a and b.

    Args:
        a: first int
        b: second int
    """
    return a * b

def divide(a: int, b: int) -> float:
    """Divide a and b.

    Args:
        a: first int
        b: second int
    """
    return a / b

memory =  MemorySaver()
config = {"configurable":{"thread_id":"1"}}

tools = [add, multiply, divide]

# Define LLM with bound tools
llm = ChatOpenAI(model="gpt-4o")
llm_with_tools = llm.bind_tools(tools)



# System message
sys_msg = SystemMessage(content="You are a helpful assistant tasked with writing performing arithmetic on a set of inputs.")

# Node
def assistant(state: MessagesState):
   ret = [llm_with_tools.invoke([sys_msg] + state["messages"])]
   return {"messages": ret}

# Build graph
builder = StateGraph(MessagesState)
builder.add_node("assistant", assistant)
builder.add_node("tools", ToolNode(tools))
builder.add_edge(START, "assistant")
builder.add_conditional_edges(
    "assistant",
    # If the latest message (result) from assistant is a tool call -> tools_condition routes to tools
    # If the latest message (result) from assistant is a not a tool call -> tools_condition routes to END
    tools_condition,
)
builder.add_edge("tools", "assistant")

# Compile graph
graph = builder.compile(checkpointer=memory)



messages = [HumanMessage(content="Add 3 and 4.")]
messages = graph.invoke({"messages": messages}, config )

for m in messages['messages']:
    m.pretty_print()



messages = [HumanMessage(content="Multiply that by 2.")]
messages = graph.invoke({"messages": messages}, config)

for m in messages['messages']:
    m.pretty_print()