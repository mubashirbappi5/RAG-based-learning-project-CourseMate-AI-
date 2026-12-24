import hashlib
import os
import tempfile
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.prompts import (
    ChatPromptTemplate,
    HumanMessagePromptTemplate,
    SystemMessagePromptTemplate,
)
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

EMBEDDING_MODEL = "models/gemini-embedding-001"
CHAT_MODEL = "gemini-3.1-flash-lite"
DEFAULT_DB_DIR = "chroma_db"

SYSTEM_PROMPT = (
    "You are a helpful assistant. Use only the provided data to answer the question. "
    "If you don't know the answer, just say that you don't know, don't try to make up an answer."
)

PROMPT_TEMPLATE = ChatPromptTemplate.from_messages(
    [
        SystemMessagePromptTemplate.from_template(SYSTEM_PROMPT),
        HumanMessagePromptTemplate.from_template("{question}\n\n{context}"),
    ]
)


def inject_custom_css() -> None:
    """Apply minimal, clean styling for the app."""
    st.markdown(
        """
        <style>
        #MainMenu {visibility: hidden;}
        footer {visibility: hidden;}
        .block-container {
            padding-top: 2.2rem;
            padding-bottom: 2rem;
            max-width: 780px;
        }
        .hero-box {
            padding: 1.4rem 1.6rem;
            border-radius: 16px;
            background: linear-gradient(135deg, rgba(99, 102, 241, 0.12), rgba(14, 165, 233, 0.10));
            border: 1px solid rgba(99, 102, 241, 0.22);
            margin-bottom: 1.4rem;
        }
        .hero-title {
            font-size: 1.85rem;
            font-weight: 700;
            letter-spacing: -0.02em;
            margin: 0 0 0.25rem 0;
        }
        .hero-subtitle {
            font-size: 0.95rem;
            opacity: 0.82;
            margin: 0;
        }
        .status-pill {
            display: inline-block;
            padding: 0.3rem 0.75rem;
            border-radius: 999px;
            font-size: 0.82rem;
            font-weight: 500;
            background: rgba(16, 185, 129, 0.14);
            color: #10b981;
            border: 1px solid rgba(16, 185, 129, 0.3);
            margin-top: 0.4rem;
        }
        .empty-state {
            text-align: center;
            padding: 2.5rem 1.5rem;
            border-radius: 16px;
            border: 1px dashed rgba(148, 163, 184, 0.35);
            margin-top: 1rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource(show_spinner=False)
def get_embedding_model() -> GoogleGenerativeAIEmbeddings:
    return GoogleGenerativeAIEmbeddings(model=EMBEDDING_MODEL)


@st.cache_resource(show_spinner=False)
def get_chat_model() -> ChatGoogleGenerativeAI:
    return ChatGoogleGenerativeAI(model=CHAT_MODEL)


def compute_files_signature(uploaded_files) -> str:
    """Create a deterministic signature for the current set of uploaded PDFs."""
    hasher = hashlib.sha256()
    for f in sorted(uploaded_files, key=lambda x: x.name):
        hasher.update(f.name.encode("utf-8"))
        hasher.update(str(f.size).encode("utf-8"))
    return hasher.hexdigest()


def build_vectorstore_from_pdfs(uploaded_files) -> tuple[Chroma, int, int]:
    """Load uploaded PDFs, split into chunks, and persist into a fresh Chroma DB."""
    all_docs = []
    with tempfile.TemporaryDirectory() as tmp_dir:
        for uploaded_file in uploaded_files:
            pdf_path = Path(tmp_dir) / uploaded_file.name
            pdf_path.write_bytes(uploaded_file.getvalue())
            loader = PyPDFLoader(str(pdf_path))
            docs = loader.load()
            for doc in docs:
                doc.metadata["source_file"] = uploaded_file.name
            all_docs.extend(docs)

    text_splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        encoding_name="cl100k_base",
        chunk_size=1000,
        chunk_overlap=200,
    )
    chunks = text_splitter.split_documents(all_docs)

    persist_dir = tempfile.mkdtemp(prefix="coursemate_chroma_")
    vectorstore = Chroma.from_documents(
        chunks,
        get_embedding_model(),
        persist_directory=persist_dir,
    )
    return vectorstore, len(all_docs), len(chunks)


def get_retriever(vectorstore: Chroma):
    return vectorstore.as_retriever(
        search_type="mmr",
        search_kwargs={"k": 3, "fetch_k": 10, "lambda_mult": 0.5},
    )


def answer_question(vectorstore: Chroma, question: str) -> tuple[str, list]:
    retriever = get_retriever(vectorstore)
    docs = retriever.invoke(question)
    context = "\n\n".join(doc.page_content for doc in docs)
    prompt = PROMPT_TEMPLATE.format_prompt(question=question, context=context)
    response = get_chat_model().invoke(prompt)
    answer_text = response.text if hasattr(response, "text") else str(response.content)
    return answer_text, docs


def init_session_state() -> None:
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "files_signature" not in st.session_state:
        st.session_state.files_signature = None
    if "vectorstore" not in st.session_state:
        st.session_state.vectorstore = None
    if "db_stats" not in st.session_state:
        st.session_state.db_stats = None


def main() -> None:
    st.set_page_config(
        page_title="CourseMate AI",
        page_icon="📚",
        layout="centered",
    )
    inject_custom_css()
    init_session_state()

    st.markdown(
        """
        <div class="hero-box">
            <div class="hero-title">📚 CourseMate AI</div>
            <p class="hero-subtitle">Upload your PDF documents — vector database builds automatically, ready for your questions.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not os.getenv("GOOGLE_API_KEY"):
        st.warning("`GOOGLE_API_KEY` is not set in `.env`. Add your Gemini API key to index PDFs and ask questions.")

    with st.sidebar:
        st.header("📄 Document")
        uploaded_files = st.file_uploader(
            "Upload PDF file(s)",
            type=["pdf"],
            accept_multiple_files=True,
            help="Uploading a PDF automatically builds a vector database for it.",
        )

        use_default_db = False
        if not uploaded_files and Path(DEFAULT_DB_DIR).exists():
            use_default_db = st.toggle(
                "Use existing local DB (`chroma_db`)",
                value=False,
                help="Query the pre-built vector database in chroma_db without uploading a new PDF.",
            )

        if uploaded_files:
            sig = compute_files_signature(uploaded_files)
            if sig != st.session_state.files_signature:
                with st.spinner("Indexing PDF into vector database..."):
                    try:
                        vs, num_pages, num_chunks = build_vectorstore_from_pdfs(uploaded_files)
                        st.session_state.vectorstore = vs
                        st.session_state.files_signature = sig
                        st.session_state.db_stats = (len(uploaded_files), num_pages, num_chunks)
                        st.session_state.messages = []
                    except Exception as exc:
                        st.error(f"Failed to index PDF: {exc}")

            if st.session_state.db_stats:
                n_files, n_pages, n_chunks = st.session_state.db_stats
                st.markdown(
                    f'<div class="status-pill">✓ Ready · {n_files} PDF · {n_pages} pages · {n_chunks} chunks</div>',
                    unsafe_allow_html=True,
                )
        elif use_default_db:
            st.session_state.vectorstore = Chroma(
                persist_directory=DEFAULT_DB_DIR,
                embedding_function=get_embedding_model(),
            )
            st.markdown(
                '<div class="status-pill">✓ Using local chroma_db</div>',
                unsafe_allow_html=True,
            )
        else:
            st.session_state.vectorstore = None
            st.session_state.files_signature = None
            st.session_state.db_stats = None

        st.divider()
        if st.button("🗑️ Clear Chat", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

    if st.session_state.vectorstore is None:
        st.markdown(
            """
            <div class="empty-state">
                <h4>No PDF indexed yet</h4>
                <p style="opacity: 0.78; margin-bottom: 0;">
                    Upload one or more PDF files in the sidebar.<br>
                    The vector database will be created automatically so you can start chatting.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("sources"):
                with st.expander("View retrieved sources"):
                    for i, src in enumerate(msg["sources"], start=1):
                        file_label = src.get("source_file", "Document")
                        page_label = src.get("page", "?")
                        st.markdown(f"**Source {i}** — `{file_label}` (page {page_label})")
                        st.caption(src.get("snippet", ""))

    if query := st.chat_input("Ask a question about your PDF..."):
        st.session_state.messages.append({"role": "user", "content": query})
        with st.chat_message("user"):
            st.markdown(query)

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    answer, docs = answer_question(st.session_state.vectorstore, query)
                    sources = [
                        {
                            "source_file": d.metadata.get("source_file", "Local DB"),
                            "page": (d.metadata.get("page", 0) + 1)
                            if isinstance(d.metadata.get("page"), int)
                            else "?",
                            "snippet": d.page_content[:350] + ("..." if len(d.page_content) > 350 else ""),
                        }
                        for d in docs
                    ]
                    st.markdown(answer)
                    if sources:
                        with st.expander("View retrieved sources"):
                            for i, src in enumerate(sources, start=1):
                                st.markdown(
                                    f"**Source {i}** — `{src['source_file']}` (page {src['page']})"
                                )
                                st.caption(src["snippet"])

                    st.session_state.messages.append(
                        {"role": "assistant", "content": answer, "sources": sources}
                    )
                except Exception as exc:
                    st.error(f"Error generating answer: {exc}")


if __name__ == "__main__":
    main()
