Subhadra AI Assistant — Agentic Vector RAG with Tool Calling & Multi-Document Search

I built and deployed Subhadra AI Assistant, an end-to-end Agentic Retrieval-Augmented Generation (RAG) application powered by LangChain, Groq, FastEmbed, and FAISS.

Instead of a static Q&A bot, this system combines semantic document intelligence with real-time Python tool execution and verifiable source citations—optimized to run smoothly within a 1GB RAM cloud environment on Streamlit Community Cloud.

⚙️ Architecture & Workflow:

Multi-Document Ingestion: Supports custom .pdf and .txt uploads parsed via PyPDF and TextLoader, chunked using RecursiveCharacterTextSplitter.

Lightweight Semantic Search: Generates dense embeddings (BAAI/bge-small-en-v1.5) via FastEmbed and indexes them in an in-memory FAISS vector store for low-latency retrieval.

Autonomous Agentic Routing: Powered by LangChain and Groq, the agent dynamically decides whether to synthesize answers from retrieved document chunks or execute custom @tool functions (such as billing calculations and service availability checks).

Grounded & Transparent: Maintains multi-turn conversational memory and attaches expandable source attributions to every response to minimize hallucinations.

🛠️ Tech Stack: Python, Streamlit, LangChain, Groq API, FastEmbed, FAISS, PyPDF

🔗 Live Demo: https://subhadra-ai-assistant-jhgzwsc2wihkfbrhqwrwjz.streamlit.app/
💻 GitHub Repository: https://github.com/SKT-SAKET/subhadra-ai-assistant

#GenerativeAI #AgenticAI #RAG #LangChain #VectorDatabase #FAISS #Groq #Python #Streamlit #MachineLearning

2. GitHub / Portfolio Project Overview (Clean & Structured)
🧠 Subhadra AI Assistant — Agentic Vector RAG with Tool Calling & Multi-Document Search
Subhadra AI Assistant is an end-to-end Agentic Retrieval-Augmented Generation (RAG) application built using LangChain, Groq, FastEmbed, and FAISS. It combines semantic document retrieval, multi-turn conversational memory, and autonomous Python tool calling to deliver grounded, context-aware responses with verifiable source citations.

Multi-Document Ingestion & Indexing: Parses .pdf and .txt files (PyPDF, TextLoader), splits content with RecursiveCharacterTextSplitter, embeds chunks using BAAI/bge-small-en-v1.5 via FastEmbed, and stores vectors in FAISS.

Autonomous Tool Calling: Equipped with custom Python tools (billing calculations, service availability checks), allowing the LangChain agent to seamlessly switch between document Q&A and live function execution.

Verifiable Source Attribution: Displays retrieved source chunks and page numbers alongside every response to ensure transparency and reduce hallucinations.

Cloud-Optimized Performance: Engineered without heavy PyTorch dependencies to deploy reliably on Streamlit Community Cloud within a 1GB RAM footprint.

Tech Stack: Python · Streamlit · LangChain · Groq API · FastEmbed · FAISS · PyPDF

Live Demo: subhadra-ai-assistant.streamlit.app

Source Code: github.com/SKT-SAKET/subhadra-ai-assistant


