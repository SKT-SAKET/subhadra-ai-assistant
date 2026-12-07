import os
from pathlib import Path
import groq
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory

# 1. API Key & Active Model Load Karein
env_path = Path(__file__).parent / ".env"
load_dotenv(dotenv_path=env_path, override=True)
api_key = os.getenv("GROQ_API_KEY")

client = groq.Groq(api_key=api_key)
ignore_words = ["whisper", "guard", "orpheus", "playai", "tts", "compound"]
chat_models = [
    m.id for m in client.models.list().data
    if not any(word in m.id.lower() for word in ignore_words)
]
llm = ChatGroq(model=chat_models[0], api_key=api_key, temperature=0.5)

# 2. Prompt jisme purani chat history rakhne ki jagah (MessagesPlaceholder) hai
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful AI assistant. Keep answers short and in Hinglish."),
    MessagesPlaceholder(variable_name="history"),
    ("human", "{input}")
])

chain = prompt | llm

# 3. Session-wise chat history store karne ke liye dictionary
store = {}
def get_session_history(session_id: str):
    if session_id not in store:
        store[session_id] = InMemoryChatMessageHistory()
    return store[session_id]

# 4. Chain ko Memory ke saath wrap karein
chatbot = RunnableWithMessageHistory(
    chain,
    get_session_history,
    input_messages_key="input",
    history_messages_key="history"
)

# Ek hi session_id ('saket_session') se baat karke memory test karein
config = {"configurable": {"session_id": "saket_session"}}

print("User: Hi, mera naam Saket hai aur main AI seekh raha hoon.")
res1 = chatbot.invoke({"input": "Hi, mera naam Saket hai aur main AI seekh raha hoon."}, config=config)
print("AI  :", res1.content, "\n")

print("User: Mera naam kya hai aur main kya seekh raha hoon?")
res2 = chatbot.invoke({"input": "Mera naam kya hai aur main kya seekh raha hoon?"}, config=config)
print("AI  :", res2.content)