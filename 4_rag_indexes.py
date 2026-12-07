import os
from pathlib import Path
import groq
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.retrievers import BM25Retriever
from langchain_core.prompts import ChatPromptTemplate

# 1. API Key & Model Setup
env_path = Path(__file__).parent / ".env"
load_dotenv(dotenv_path=env_path, override=True)
api_key = os.getenv("GROQ_API_KEY")

client = groq.Groq(api_key=api_key)
ignore_words = ["whisper", "guard", "orpheus", "playai", "tts", "compound"]
chat_models = [
    m.id for m in client.models.list().data
    if not any(word in m.id.lower() for word in ignore_words)
]
llm = ChatGroq(model=chat_models[0], api_key=api_key, temperature=0.2)

# 2. Document Load aur Split (Chunking)
notes_path = Path(__file__).parent / "sample_notes.txt"
loader = TextLoader(str(notes_path), encoding="utf-8")
docs = loader.load()

splitter = RecursiveCharacterTextSplitter(chunk_size=150, chunk_overlap=20)
chunks = splitter.split_documents(docs)

# 3. Retriever banayein (Bina kisi extra API key ke fast keyword/semantic search)
retriever = BM25Retriever.from_documents(chunks)
retriever.k = 2

# 4. RAG Query Run Karein
question = "Subhadra Home Care kis city mein launch ho raha hai aur kya services deta hai?"
relevant_docs = retriever.invoke(question)
context_text = "\n".join([doc.page_content for doc in relevant_docs])

prompt = ChatPromptTemplate.from_template(
    "Sirf neeche diye gaye Context ke basis par Hinglish mein jawab dein:\n\nContext:\n{context}\n\nQuestion: {question}"
)

chain = prompt | llm
response = chain.invoke({"context": context_text, "question": question})

print("Retrieved Context:\n", context_text, "\n")
print("RAG AI Answer:\n", response.content)