# main.py
from typing import TypedDict, List
import os
from datetime import datetime

from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, AIMessage
from langgraph.graph import StateGraph, END

# Optional LangSmith (only Client)
from langsmith import Client

# --------- LOAD ENV ---------
load_dotenv(dotenv_path=".env")

# --------- LANGSMITH CLIENT ---------
# Create a LangSmith client for logging runs (optional)
ls_client = Client(api_key=os.getenv("LANGSMITH_API_KEY"))

# --------- STATE ---------
class ChatState(TypedDict):
    messages: List

# --------- LLM ---------
llm = ChatGroq(
    model="llama-3.1-8b-instant",
    temperature=0,
    api_key=os.getenv("GROQ_API_KEY"),
)

# --------- TOOL ---------
def get_current_time() -> str:
    return datetime.now().strftime("%H:%M:%S")

# --------- GRAPH NODE ---------
def chat_node(state: ChatState) -> ChatState:
    last_msg = state["messages"][-1].content.lower()

    # TOOL ROUTING
    if "time" in last_msg:
        ai_msg = AIMessage(content=f"The current time is {get_current_time()}")
        state["messages"].append(ai_msg)
    else:
        response = llm.invoke(state["messages"])
        state["messages"].append(response)

    # Log the run to LangSmith (optional)
    try:
        ls_client.create_run(
            name="LangGraph Chat",
            run_type="chain",
            inputs={"messages": [m.content for m in state["messages"]]},
            outputs={"response": state["messages"][-1].content},
            project_name=os.getenv("LANGCHAIN_PROJECT", "default"),
            start_time=datetime.utcnow(),
            end_time=datetime.utcnow(),
        )
    except Exception as e:
        print("Warning: LangSmith logging failed:", e)

    return state

# --------- GRAPH ---------
graph = StateGraph(ChatState)
graph.add_node("chat", chat_node)
graph.set_entry_point("chat")
graph.add_edge("chat", END)

app = graph.compile()

# --------- CLI ---------
if __name__ == "__main__":
    print("LangGraph + Groq Chatbot with Time Tool (type 'exit' to quit)\n")

    state: ChatState = {"messages": []}

    while True:
        user_input = input("You: ")
        if user_input.lower() == "exit":
            break

        state["messages"].append(HumanMessage(content=user_input))
        state = app.invoke(state)

        print("AI:", state["messages"][-1].content)
