import os
from pathlib import Path
import groq
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, ToolMessage

# 1. API Key & Active Tool-Calling Model Load Karein
env_path = Path(__file__).parent / ".env"
load_dotenv(dotenv_path=env_path, override=True)
api_key = os.getenv("GROQ_API_KEY")

client = groq.Groq(api_key=api_key)
ignore_words = ["whisper", "guard", "orpheus", "playai", "tts", "compound"]
chat_models = [
    m.id for m in client.models.list().data
    if not any(word in m.id.lower() for word in ignore_words)
]
llm = ChatGroq(model=chat_models[0], api_key=api_key, temperature=0)

# 2. Custom Python Tools Define Karein (@tool decorator se)
@tool
def calculate_nursing_bill(days: int, daily_rate: float) -> str:
    """Calculates total home nursing bill including 5% service tax."""
    subtotal = days * daily_rate
    total = subtotal * 1.05
    return f"Subtotal: INR {subtotal:.2f}, Total with 5% tax: INR {total:.2f}"

@tool
def check_service_availability(city: str) -> str:
    """Checks if Subhadra Home Care operates in the given city."""
    active_cities = {
        "hyderabad": "Active now (Gachibowli, Madhapur, Kondapur, Jubilee Hills, Financial District)",
        "bengaluru": "Launching soon in Phase 2",
        "delhi": "Launching soon in Phase 2"
    }
    return active_cities.get(city.lower().strip(), "Currently not available in this city.")

# Tools list aur lookup dictionary
tools = [calculate_nursing_bill, check_service_availability]
tool_map = {t.name: t for t in tools}

# 3. LLM ke saath Tools Bind Karein
llm_with_tools = llm.bind_tools(tools)

# 4. Agent Execution Loop (Model khud tool choose karega aur final answer dega)
query = "Kya Hyderabad mein service available hai? Aur agar 12 din ke liye 1850 INR per day par nurse chahiye toh total bill kitna banega?"
print("User Query:", query, "\n")

messages = [HumanMessage(content=query)]
ai_msg = llm_with_tools.invoke(messages)
messages.append(ai_msg)

# Agar LLM ne tools call karne ka decision liya hai, toh unhe execute karein
if ai_msg.tool_calls:
    for call in ai_msg.tool_calls:
        print(f"Agent Calling Tool -> {call['name']} with args {call['args']}")
        tool_output = tool_map[call["name"]].invoke(call["args"])
        messages.append(ToolMessage(content=str(tool_output), tool_call_id=call["id"]))

    # Tool outputs wapas LLM ko bhej kar final human-friendly jawab lein
    final_response = llm_with_tools.invoke(messages)
    print("\nFinal Agent Answer:\n", final_response.content)
else:
    print("\nFinal Answer:\n", ai_msg.content)