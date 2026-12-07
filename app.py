import os
import tempfile
from pathlib import Path
import groq
import streamlit as st
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage, ToolMessage
from langchain_core.documents import Document
from langchain_community.document_loaders import TextLoader, PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings.fastembed import FastEmbedEmbeddings
from langchain_community.vectorstores import FAISS

# 1. Page Setup & Safe API Key Loading (.env + Streamlit Cloud Secrets)
st.set_page_config(page_title="Subhadra Agentic Vector RAG", page_icon="🧠", layout="wide")
st.title("🧠 Subhadra AI Assistant (Complete Vector RAG + Memory + Tools)")

env_path = Path(__file__).parent / ".env"
load_dotenv(dotenv_path=env_path, override=True)

api_key = os.getenv("GROQ_API_KEY")
if not api_key:
    try:
        api_key = st.secrets["GROQ_API_KEY"]
    except Exception:
        api_key = None

if not api_key:
    st.error("GROQ_API_KEY missing! Add it to .env locally or Streamlit Cloud Secrets.")
    st.stop()

# 2. Active Chat Model Auto-Select (Cached)
@st.cache_resource
def load_llm():
    client = groq.Groq(api_key=api_key)
    ignore_words = ["whisper", "guard", "orpheus", "playai", "tts", "compound"]
    chat_models = [
        m.id for m in client.models.list().data
        if not any(word in m.id.lower() for word in ignore_words)
    ]
    return ChatGroq(model=chat_models[0], api_key=api_key, temperature=0.2)

# 3. Lightweight FastEmbed Model (Low RAM, Free, No Extra API Key)
@st.cache_resource
def load_embeddings():
    return FastEmbedEmbeddings(model_name="BAAI/bge-small-en-v1.5")

embeddings = load_embeddings()


# 4. Sidebar: PDF / TXT Upload & Vector Store Builder
with st.sidebar:
    st.header("📚 Knowledge Base (Vector DB)")
    uploaded_files = st.file_uploader(
        "Upload PDF or TXT files (optional)",
        type=["pdf", "txt"],
        accept_multiple_files=True
    )
    st.caption("Default knowledge base (`sample_notes.txt`) is always loaded.")

# File signature banayein taaki naya PDF upload hote hi cache update ho
file_signature = tuple((f.name, f.size) for f in uploaded_files) if uploaded_files else ()

@st.cache_resource
def build_vector_store(sig, _files):
    all_docs = []

    default_notes = Path(__file__).parent / "sample_notes.txt"
    if default_notes.exists():
        docs = TextLoader(str(default_notes), encoding="utf-8").load()
        for d in docs:
            d.metadata["source_name"] = "sample_notes.txt"
        all_docs.extend(docs)

    if _files:
        for file in _files:
            suffix = Path(file.name).suffix.lower()
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                tmp.write(file.getvalue())
                tmp_path = tmp.name

            loader = PyPDFLoader(tmp_path) if suffix == ".pdf" else TextLoader(tmp_path, encoding="utf-8")
            file_docs = loader.load()
            for d in file_docs:
                d.metadata["source_name"] = file.name
            all_docs.extend(file_docs)
            os.remove(tmp_path)

    if not all_docs:
        all_docs.append(Document(page_content="Subhadra Home Care AI Assistant.", metadata={"source_name": "default"}))

    splitter = RecursiveCharacterTextSplitter(chunk_size=600, chunk_overlap=100)
    chunks = splitter.split_documents(all_docs)

    vector_db = FAISS.from_documents(chunks, embeddings)
    return vector_db

vector_db = build_vector_store(file_signature, uploaded_files)
retriever = vector_db.as_retriever(search_type="similarity", search_kwargs={"k": 5})

# 5. Custom Agent Tools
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

tools = [calculate_nursing_bill, check_service_availability]
tool_map = {t.name: t for t in tools}
llm = load_llm().bind_tools(tools)

# 6. Chat Memory
if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    role = "user" if isinstance(msg, HumanMessage) else "assistant"
    if isinstance(msg, (HumanMessage, AIMessage)) and msg.content:
        with st.chat_message(role):
            st.markdown(msg.content)

# 7. User Query Handling (Semantic Retrieval + Tool Execution)
if user_query := st.chat_input("Ask anything from your documents, check cities, or calculate bills..."):
    st.session_state.messages.append(HumanMessage(content=user_query))
    with st.chat_message("user"):
        st.markdown(user_query)

    relevant_docs = retriever.invoke(user_query)
    rag_context = "\n\n".join(
        [f" {d.page_content}" for d in relevant_docs]
    )

    system_msg = SystemMessage(
        content=(
            "You are an intelligent AI assistant. Answer clearly in Hinglish based on the retrieved context and tools. "
            "If you use information from the context, be accurate.\n\n"
            f"Retrieved Context:\n{rag_context}"
        )
    )

    conversation = [system_msg] + st.session_state.messages

    with st.chat_message("assistant"):
        with st.spinner("Searching Vector DB & Thinking..."):
            ai_msg = llm.invoke(conversation)
            conversation.append(ai_msg)

            if ai_msg.tool_calls:
                for call in ai_msg.tool_calls:
                    st.caption(f"⚙️ Tool Executed: `{call['name']}`")
                    tool_result = tool_map[call["name"]].invoke(call["args"])
                    conversation.append(ToolMessage(content=str(tool_result), tool_call_id=call["id"]))
                final_msg = llm.invoke(conversation)
            else:
                final_msg = ai_msg

            st.markdown(final_msg.content)

            with st.expander("📄 View Retrieved Vector Sources (Citations)"):
                for idx, doc in enumerate(relevant_docs, 1):
                    src = doc.metadata.get("source_name", "Unknown")
                    page = doc.metadata.get("page", None)
                    page_info = f" (Page {page + 1})" if page is not None else ""
                    st.markdown(f"**{idx}. {src}{page_info}:** {doc.page_content}")

            st.session_state.messages.append(AIMessage(content=final_msg.content))
