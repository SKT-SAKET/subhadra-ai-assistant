# 🧠 Subhadra AI Assistant — Agentic Vector RAG

[![Streamlit App](https://img.shields.io/badge/Streamlit-Live%20Demo-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://subhadra-ai-assistant-jhgzwsc2wihkfbrhqwrwjz.streamlit.app)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![LangChain](https://img.shields.io/badge/LangChain-Agentic%20RAG-1C3C3C?style=for-the-badge)](https://www.langchain.com/)
[![Groq](https://img.shields.io/badge/Groq-Fast%20Inference-F55036?style=for-the-badge)](https://groq.com/)

An end-to-end **Agentic Retrieval-Augmented Generation (RAG)** assistant powered by **LangChain, Groq LLM, FastEmbed, and FAISS**. It combines multi-document semantic vector search with conversational memory and dynamic Python tool calling—optimized to run smoothly within a 1GB RAM cloud environment.

---

## ✨ Key Features

- **📚 Multi-Document Semantic Vector Search:** Upload custom `.pdf` or `.txt` files via the sidebar for real-time text chunking (`RecursiveCharacterTextSplitter`), dense embedding (`BAAI/bge-small-en-v1.5`), and **FAISS** similarity search.
- **⚙️ Autonomous Tool Calling (`@tool`):** The LLM dynamically decides whether to answer from retrieved documents or execute custom Python functions (e.g., billing calculations with tax, city service availability checks).
- **📄 Verifiable Source Citations:** Every response includes an expandable **Retrieved Vector Sources** section showing exact source filenames and page numbers to prevent hallucinations.
- **💬 Multi-Turn Conversational Memory:** Maintains session-level chat history for natural follow-up questions.
- **⚡ Lightweight Cloud Deployment:** Built with `FastEmbed` instead of heavy PyTorch dependencies, keeping memory usage low for fast deployment on **Streamlit Community Cloud**.

---

## 🛠️ Tech Stack

| Component | Technology |
| :--- | :--- |
| **Frontend UI** | Streamlit |
| **LLM & Inference** | Groq API (`ChatGroq` with dynamic model selection) |
| **Orchestration** | LangChain (`langchain-core`, `langchain-community`, `langchain-groq`) |
| **Embeddings** | FastEmbed (`BAAI/bge-small-en-v1.5`) |
| **Vector Store** | FAISS (`faiss-cpu`) |
| **Document Loaders** | PyPDF, TextLoader |

---

## 🏗️ How It Works

1. **Ingestion & Indexing:** Uploaded PDFs/TXT files (alongside default notes) are split into overlapping chunks and converted into vector embeddings stored in an in-memory **FAISS** index.
2. **Semantic Retrieval:** On each user query, the retriever fetches the top-$k$ most relevant document chunks.
3. **Agentic Reasoning & Tools:** The LLM receives the retrieved context, chat history, and bound Python tools—either synthesizing a grounded answer or invoking the appropriate tool before responding.

---

## 🚀 Run Locally

### 1. Clone the Repository
```bash
git clone [https://github.com/SKT-SAKET/subhadra-ai-assistant.git](https://github.com/SKT-SAKET/subhadra-ai-assistant.git)
cd subhadra-ai-assistant
