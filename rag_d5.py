import os
import tempfile
import streamlit as st
from dotenv import load_dotenv
from datetime import datetime

# LangChain primitives
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma


# ── Setup ──────────────────────────────────────────────────────────────────────
load_dotenv()
st.set_page_config(page_title="📝 RAG Q&A", layout="wide", initial_sidebar_state="expanded")

# Custom CSS for better UI
st.markdown("""
    <style>
    .stChatMessage {
        padding: 1rem;
        border-radius: 0.5rem;
        margin-bottom: 1rem;
    }
    .chat-history-container {
        max-height: 500px;
        overflow-y: auto;
        padding: 1rem;
        background-color: #f0f2f6;
        border-radius: 0.5rem;
    }
    .pdf-info {
        background-color: #e8f4f8;
        padding: 0.5rem;
        border-radius: 0.3rem;
        margin: 0.2rem 0;
    }
    </style>
""", unsafe_allow_html=True)

st.title("📝 RAG Q&A with Multiple PDFs + Chat History")

# ── Sidebar Configuration ──────────────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Configuration")
    
    # API Key
    api_key_input = st.text_input("Groq API Key", type="password", help="Enter your Groq API key")
    
    st.divider()
    
    # Advanced Settings
    with st.expander("🔧 Advanced Settings"):
        chunk_size = st.slider("Chunk Size", 500, 2000, 1000, 100, 
                               help="Size of text chunks for processing")
        chunk_overlap = st.slider("Chunk Overlap", 0, 500, 150, 50,
                                  help="Overlap between chunks")
        num_results = st.slider("Number of Results", 3, 10, 5, 1,
                               help="Number of chunks to retrieve")
        temperature = st.slider("AI Temperature", 0.0, 1.0, 0.1, 0.1,
                               help="Higher = more creative, Lower = more focused")
    
    st.divider()
    
    # Theme toggle
    theme = st.selectbox("🎨 Theme", ["Light", "Dark"])
    
    st.divider()
    
    # Instructions
    st.caption("📖 **How to use:**")
    st.caption("1. Enter your Groq API Key")
    st.caption("2. Upload one or more PDFs")
    st.caption("3. Ask questions about the content")
    st.caption("4. View chat history and sources")

# Accept key from input OR .env
api_key = api_key_input or os.getenv("GROQ_API_KEY")
if not api_key:
    st.warning("🔑 Please enter your Groq API Key (or set GROQ_API_KEY in .env).")
    st.stop()

# ── Initialize Models ──────────────────────────────────────────────────────────
@st.cache_resource
def load_embeddings():
    return HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

embeddings = load_embeddings()
llm = ChatGroq(groq_api_key=api_key, model_name="openai/gpt-oss-20b", temperature=temperature)

# ── Session State Initialization ───────────────────────────────────────────────
if "chathistory" not in st.session_state:
    st.session_state.chathistory = {}
if "uploaded_pdfs_info" not in st.session_state:
    st.session_state.uploaded_pdfs_info = []
if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None
if "current_session" not in st.session_state:
    st.session_state.current_session = "default_session"

# ── Upload PDFs ────────────────────────────────────────────────────────────────
st.subheader("📚 Upload Documents")
col1, col2 = st.columns([3, 1])

with col1:
    uploaded_files = st.file_uploader(
        "Upload PDF files", 
        type="pdf", 
        accept_multiple_files=True,
        help="Drag and drop multiple PDF files here"
    )

with col2:
    if uploaded_files and st.button("🗑️ Clear All PDFs"):
        st.session_state.uploaded_pdfs_info = []
        st.session_state.vectorstore = None
        st.rerun()

# Display uploaded PDFs info
if uploaded_files:
    st.markdown("### 📄 Uploaded Files:")
    for idx, pdf in enumerate(uploaded_files, 1):
        file_size = len(pdf.getvalue()) / 1024  # KB
        st.markdown(f"""
        <div class="pdf-info">
            {idx}. <strong>{pdf.name}</strong> - {file_size:.1f} KB
        </div>
        """, unsafe_allow_html=True)

if not uploaded_files:
    st.info("👆 Please upload one or more PDFs to begin.")
    st.stop()

# ── Process PDFs ───────────────────────────────────────────────────────────────
with st.spinner("🔄 Processing PDFs..."):
    all_docs = []
    tmp_paths = []

    for pdf in uploaded_files:
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".pdf")
        tmp.write(pdf.getvalue())
        tmp.close()
        tmp_paths.append(tmp.name)

        loader = PyPDFLoader(tmp.name)
        docs = loader.load()
        for d in docs:
            d.metadata["source_file"] = pdf.name
        all_docs.extend(docs)

    st.success(f"✅ Loaded {len(all_docs)} pages from {len(uploaded_files)} PDFs")

    # Clean up temp files
    for p in tmp_paths:
        try:
            os.unlink(p)
        except Exception:
            pass

    # ── Chunking ───────────────────────────────────────────────────────────────
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, 
        chunk_overlap=chunk_overlap
    )
    splits = text_splitter.split_documents(all_docs)

    # ── Vectorstore ────────────────────────────────────────────────────────────
    st.session_state.vectorstore = Chroma.from_documents(splits, embeddings)
    retriever = st.session_state.vectorstore.as_retriever(
        search_type="mmr",
        search_kwargs={"k": num_results, "fetch_k": 20}
    )

    st.sidebar.success(f"🔍 Indexed {len(splits)} chunks for retrieval")

# ── Helper Functions ───────────────────────────────────────────────────────────
def _join_docs(docs, max_chars=7000):
    chunks, total = [], 0
    for d in docs:
        piece = d.page_content
        if total + len(piece) > max_chars:
            break
        chunks.append(piece)
        total += len(piece)
    return "\n\n---\n\n".join(chunks)

def get_history(session_id: str):
    if session_id not in st.session_state.chathistory:
        st.session_state.chathistory[session_id] = ChatMessageHistory()
    return st.session_state.chathistory[session_id]

def export_chat_history(session_id: str):
    history = get_history(session_id)
    messages = history.messages
    
    export_text = f"Chat History Export - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
    export_text += f"Session ID: {session_id}\n"
    export_text += "=" * 60 + "\n\n"
    
    for msg in messages:
        role = "User" if msg.type == "human" else "Assistant"
        export_text += f"{role}:\n{msg.content}\n\n" + "-" * 60 + "\n\n"
    
    return export_text

# ── Prompts ────────────────────────────────────────────────────────────────────
contextualize_q_prompt = ChatPromptTemplate.from_messages([
    ("system",
     "You are a helpful assistant that rewrites the user's latest question into a "
     "standalone search query, using the chat history for context. "
     "Return only the rewritten query, no preamble."),
    MessagesPlaceholder("chat_history"),
    ("human", "{input}")
])

qa_prompt = ChatPromptTemplate.from_messages([
    ("system",
     "You are a STRICT RAG assistant. You MUST answer using only the provided context.\n"
     "If the context does not contain the answer, then reply exactly: "
     "'Out of scope - not found in provided documents.'\n"
     "Do NOT use outside knowledge.\n\n"
     "Context:\n{context}"),
    MessagesPlaceholder("chat_history"),
    ("human", "{input}")
])

# ── Session Management ─────────────────────────────────────────────────────────
st.divider()
col1, col2, col3, col4 = st.columns([2, 1, 1, 1])

with col1:
    session_id = st.text_input("🆔 Session ID", value=st.session_state.current_session)
    st.session_state.current_session = session_id

with col2:
    if st.button("🆕 New Session"):
        new_session = f"session_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        st.session_state.current_session = new_session
        st.rerun()

with col3:
    if st.button("🗑️ Clear Chat"):
        if session_id in st.session_state.chathistory:
            st.session_state.chathistory[session_id] = ChatMessageHistory()
        st.rerun()

with col4:
    history = get_history(session_id)
    if history.messages:
        export_text = export_chat_history(session_id)
        st.download_button(
            "💾 Export",
            export_text,
            file_name=f"chat_history_{session_id}.txt",
            mime="text/plain"
        )

# ── Display Chat History ───────────────────────────────────────────────────────
st.subheader("💬 Chat History")
history = get_history(session_id)

if history.messages:
    for msg in history.messages:
        role = "user" if msg.type == "human" else "assistant"
        with st.chat_message(role):
            st.write(msg.content)
else:
    st.info("No messages yet. Start by asking a question below!")

# ── Chat Input ─────────────────────────────────────────────────────────────────
user_q = st.chat_input("💬 Ask a question about your PDFs...")

if user_q and st.session_state.vectorstore:
    retriever = st.session_state.vectorstore.as_retriever(
        search_type="mmr",
        search_kwargs={"k": num_results, "fetch_k": 20}
    )
    
    with st.spinner("🤔 Thinking..."):
        # 1) Rewrite question with history
        rewrite_msgs = contextualize_q_prompt.format_messages(
            chat_history=history.messages,
            input=user_q
        )
        try:
            standalone_q = llm.invoke(rewrite_msgs).content.strip()
        except Exception as e:
            st.error(f"❌ LLM rewrite error: {e}")
            st.stop()

        # 2) Retrieve docs
        docs = retriever.invoke(standalone_q)

        if not docs:
            answer = "Out of scope - not found in provided documents."
        else:
            # 3) Build context
            context_str = _join_docs(docs)

            # 4) Get answer
            qa_msgs = qa_prompt.format_messages(
                chat_history=history.messages,
                input=user_q,
                context=context_str
            )
            try:
                answer = llm.invoke(qa_msgs).content
            except Exception as e:
                st.error(f"❌ LLM answer error: {e}")
                st.stop()

        # 5) Display and save
        with st.chat_message("user"):
            st.write(user_q)
        
        with st.chat_message("assistant"):
            st.write(answer)
        
        history.add_user_message(user_q)
        history.add_ai_message(answer)

        # ── Source Information ─────────────────────────────────────────────────
        if docs:
            with st.expander("📑 View Sources"):
                for i, doc in enumerate(docs, 1):
                    source_file = doc.metadata.get('source_file', 'Unknown')
                    page_num = doc.metadata.get('page', '?')
                    st.markdown(f"**Source {i}: {source_file} (Page {page_num})**")
                    st.text(doc.page_content[:400] + "..." if len(doc.page_content) > 400 else doc.page_content)
                    st.divider()

        # ── Debug Information ──────────────────────────────────────────────────
        with st.expander("🧪 Debug Information"):
            st.write("**Rewritten Query:**")
            st.code(standalone_q, language="text")
            st.write(f"**Retrieved Chunks:** {len(docs)}")
            st.write(f"**Temperature:** {temperature}")
            st.write(f"**Chunk Size:** {chunk_size}")

    st.rerun()

# ── Footer ─────────────────────────────────────────────────────────────────────
st.divider()
st.caption("Built with ❤️ using Streamlit, LangChain, and Groq")