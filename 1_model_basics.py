import os
from pathlib import Path
import groq
from dotenv import load_dotenv
from langchain_groq import ChatGroq

# 1. .env file se API key load karein
env_path = Path(__file__).parent / ".env"
load_dotenv(dotenv_path=env_path, override=True)
api_key = os.getenv("GROQ_API_KEY")

# 2. Aapke account par active saare models ki live list nikalein
client = groq.Groq(api_key=api_key)
available_models = [m.id for m in client.models.list().data]
print("All Active Models:", available_models, "\n")

# 3. Audio/TTS/Guard models ko hata kar sirf asli Text Chat LLMs filter karein
ignore_words = ["whisper", "guard", "orpheus", "playai", "tts", "compound"]
chat_models = [m for m in available_models if not any(word in m.lower() for word in ignore_words)]

selected_model = chat_models[0]
print(f"Selected Chat LLM: {selected_model}\n")

# 4. LLM run karein
llm = ChatGroq(model=selected_model, api_key=api_key, temperature=0.7)
response = llm.invoke("Explain what an LLM is in 2 simple Hinglish sentences.")
print("AI Response:\n", response.content)