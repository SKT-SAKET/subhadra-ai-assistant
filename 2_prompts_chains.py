import os
from pathlib import Path
import groq
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate

# 1. API key load karein aur active chat model auto-select karein
env_path = Path(__file__).parent / ".env"
load_dotenv(dotenv_path=env_path, override=True)
api_key = os.getenv("GROQ_API_KEY")

client = groq.Groq(api_key=api_key)
ignore_words = ["whisper", "guard", "orpheus", "playai", "tts", "compound"]
chat_models = [
    m.id for m in client.models.list().data
    if not any(word in m.id.lower() for word in ignore_words)
]
llm = ChatGroq(model=chat_models[0], api_key=api_key, temperature=0.3)

# 2. Structured Output ka format define karein (Pydantic Schema)
class ConceptGuide(BaseModel):
    definition: str = Field(description="Simple 2-line Hinglish definition")
    real_life_example: str = Field(description="One practical everyday example in Hinglish")
    key_takeaway: str = Field(description="One short tip to remember this concept")

# LLM ko structured output dene ke liye bind karein
structured_llm = llm.with_structured_output(ConceptGuide)

# 3. Reusable Prompt Template banayein
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are an expert AI teacher who explains technical topics in simple Hinglish."),
    ("user", "Explain the concept of {topic}.")
])

# 4. Chain banayein: Prompt -> Structured LLM
chain = prompt | structured_llm

# 5. Chain ko alag-alag topics ke saath run karein
result = chain.invoke({"topic": "Vector Embeddings"})

print("--- Structured Chain Output ---")
print("Definition :", result.definition)
print("Example    :", result.real_life_example)
print("Takeaway   :", result.key_takeaway)