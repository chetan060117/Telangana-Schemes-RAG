import os
import shutil
import tempfile
import streamlit as st
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
from langchain_community.chat_models import ChatOllama
from langchain_community.document_loaders import (
    PyPDFLoader,
    CSVLoader,
    TextLoader,
    WebBaseLoader,
)
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings, ChatOllama
# Updated import to resolve deprecation warning
from langchain_community.vectorstores import Chroma

# --- CONFIGURATION ---
PERSIST_DIR = "./chroma_db_telangana"
DEFAULT_EMBED_MODEL = os.getenv("EMBEDDING_MODEL", "nomic-embed-text:latest")
DEFAULT_LLM = os.getenv("LLM", "mistral:7b")

# --- UI SETUP ---
st.set_page_config(layout="wide", page_title="Telangana Schemes Chatbot")
st.header("Telangana Government Schemes Chatbot 🇮🇳")
st.info(
    "Welcome! Upload documents related to Telangana government schemes. "
    "Then, ask me questions about them. I will only answer questions relevant to the uploaded content."
)

# --- SIDEBAR ---
with st.sidebar:
    st.title("Settings")
    st.markdown("---")
    MODEL = st.selectbox("Choose a text model", [DEFAULT_LLM])
    EMBED_MODEL = st.selectbox("Choose an embedding model", [DEFAULT_EMBED_MODEL])

    st.markdown("---")
    st.subheader("Upload Documents")
    st.info("Please upload PDF files containing information about Telangana government schemes.")
    uploaded_files = st.file_uploader(
        "Upload PDF files",
        type=["pdf"],
        accept_multiple_files=True,
        label_visibility="collapsed"
    )
    url_input = st.text_input("Or paste a web URL")
    st.markdown("---")

# --- INITIALIZE SESSION STATE ---
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# --- CORE FUNCTIONS ---

@st.cache_resource
def get_embeddings(model_name):
    """Initializes and returns the Ollama embeddings."""
    return OllamaEmbeddings(model=model_name)

@st.cache_resource
def get_vectorstore(_embeddings, persist_dir):
    """Initializes and returns the Chroma vector store."""
    os.makedirs(persist_dir, exist_ok=True)
    return Chroma(persist_directory=persist_dir, embedding_function=_embeddings)

# --- VECTORSTORE AND EMBEDDINGS ---
embeddings = get_embeddings(EMBED_MODEL)
vectorstore = get_vectorstore(embeddings, PERSIST_DIR)
retriever = vectorstore.as_retriever(search_type="similarity", search_kwargs={"k": 5})

# --- SIDEBAR ACTIONS ---
if st.sidebar.button("🗑️ Reset Database"):
    try:
        if os.path.exists(PERSIST_DIR):
            shutil.rmtree(PERSIST_DIR)
        st.sidebar.success("✅ Database cleared successfully.")
        st.session_state.chat_history = []
        # Re-initialize to create a new collection
        vectorstore = get_vectorstore(embeddings, PERSIST_DIR)
        st.rerun()
    except Exception as e:
        st.sidebar.error(f"⚠️ Reset failed: {e}")

# --- DOCUMENT PROCESSING ---
all_docs = []

# Handle file uploads
if uploaded_files:
    for uploaded_file in uploaded_files:
        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
                tmp_file.write(uploaded_file.getvalue())
                tmp_path = tmp_file.name

            loader = PyPDFLoader(tmp_path)
            all_docs.extend(loader.load())
        except Exception as e:
            st.sidebar.error(f"Failed to load {uploaded_file.name}: {e}")
        finally:
            if 'tmp_path' in locals() and os.path.exists(tmp_path):
                os.remove(tmp_path)

# Handle web URL ingestion
if url_input:
    try:
        loader = WebBaseLoader(url_input)
        all_docs.extend(loader.load())
    except Exception as e:
        st.sidebar.error(f"❌ Failed to load URL: {e}")

# If new docs are found, split and add to ChromaDB
if all_docs:
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=700, chunk_overlap=70)
    split_docs = text_splitter.split_documents(all_docs)

    st.sidebar.write(f"📄 Loaded {len(all_docs)} documents, split into {len(split_docs)} chunks.")

    with st.sidebar.status("Embedding documents...", expanded=True) as status:
        try:
            vectorstore.add_documents(split_docs)
            status.update(label="✅ Documents embedded successfully.", state="complete")
        except Exception as e:
            status.update(label="Error during embedding.", state="error")
            st.error(f"Failed to add documents to ChromaDB. Please ensure Ollama is running.\n\nError: {e}")
            st.stop()

# --- CUSTOM PROMPT TEMPLATE ---
# This is the key modification to handle irrelevant questions.
prompt_template = """
You are a helpful assistant dedicated to providing information about Telangana government schemes.
Your goal is to answer questions strictly based on the context provided.

CONTEXT:
{context}

QUESTION:
{question}

INSTRUCTIONS:
1. Analyze the user's QUESTION and the provided CONTEXT.
2. If the CONTEXT contains relevant information to answer the QUESTION, provide a clear and concise answer based ONLY on that context.
3. If the CONTEXT does not contain relevant information, or if the QUESTION is unrelated to Telangana government schemes, you MUST respond with:
   "I can only answer questions related to Telangana government schemes based on the provided documents. Please ask a relevant question."
4. Do not invent answers or use external knowledge.
"""

PROMPT = PromptTemplate(
    template=prompt_template, input_variables=["context", "question"]
)

# --- DISPLAY CHAT HISTORY ---
for msg in st.session_state.chat_history:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# --- CHAT LOGIC ---
if prompt := st.chat_input("Ask a question about Telangana schemes..."):
    st.session_state.chat_history.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                llm = ChatOllama(model=MODEL)
                qa_chain = RetrievalQA.from_chain_type(
                    llm=llm,
                    chain_type="stuff",
                    retriever=retriever,
                    return_source_documents=True,
                    chain_type_kwargs={"prompt": PROMPT}
                )

                res = qa_chain.invoke({"query": prompt})

                full_response = res.get("result", "⚠️ No response generated.")
                srcs = res.get("source_documents", [])

                st.markdown(full_response)

                if srcs and "I can only answer questions" not in full_response:
                    with st.expander("📑 View Sources"):
                        for i, doc in enumerate(srcs):
                            source_name = os.path.basename(doc.metadata.get('source', 'N/A'))
                            st.write(f"**Source {i+1}:** `{source_name}`")
                            st.caption(f"> {doc.page_content[:250]}...")

                st.session_state.chat_history.append({"role": "assistant", "content": full_response})

            except Exception as e:
                st.error(f"An error occurred: {e}")
