# 📚 CourseMate AI

A Retrieval-Augmented Generation (RAG) application built with **LangChain**, **Google Gemini**, **ChromaDB**, and **Streamlit**. Upload your PDF documents, automatically build a vector database, and ask questions grounded strictly in your course materials.

---

## ✨ Features

- **Minimal Streamlit Web UI (`app.py`)**:
  - Upload one or more PDF files via the sidebar.
  - **Automatic Vector DB Creation**: Uploaded PDFs are automatically loaded, split into token-aware chunks, embedded with Google Gemini, and indexed into a Chroma vector store.
  - **Context-Aware Q&A**: Uses Maximum Marginal Relevance (MMR) retrieval and `gemini-3.1-flash-lite` to answer questions strictly from the retrieved context.
  - **Source Citations**: Expandable **View retrieved sources** panel showing the source file, page number, and text snippet used for each answer.
  - **Local DB Toggle**: Optionally query the pre-built `chroma_db/` without uploading a new PDF.
- **CLI RAG Pipeline (`create_database.py` & `main.py`)**:
  - Index `document loaders/GRU.pdf` into `chroma_db/` and query it interactively from the terminal.
- **RAG Learning Modules**:
  - Hands-on scripts exploring document loaders (`PyPDFLoader`, `TextLoader`, `WebBaseLoader`), text splitters, Chroma vector stores, and `ArxivRetriever`.

---

## 📁 Project Structure

```text
CourseMate Ai/
├── app.py                     # Streamlit web UI (auto PDF indexing + chat + citations)
├── create_database.py         # CLI script to build ChromaDB from document loaders/GRU.pdf
├── main.py                    # CLI interactive Q&A loop using chroma_db
├── requirements.txt           # Python dependencies
├── .streamlit/
│   └── config.toml            # Streamlit configuration
├── document loaders/
│   ├── GRU.pdf                # Sample course PDF
│   ├── notes.txt              # Sample text file
│   ├── pdf.py                 # PyPDFLoader + RecursiveCharacterTextSplitter example
│   ├── test.py                # TextLoader + CharacterTextSplitter example
│   └── page.py                # WebBaseLoader example
├── vector store/
│   └── DB.py                  # ChromaDB creation and similarity search example
├── Retrievers/
│   └── arixv.py               # ArxivRetriever example
└── chroma_db/                 # Persisted local Chroma vector database
```

---

## 🛠️ Tech Stack

- **LLM**: `gemini-3.1-flash-lite` (`ChatGoogleGenerativeAI`)
- **Embeddings**: `models/gemini-embedding-001` (`GoogleGenerativeAIEmbeddings`)
- **Vector Store**: ChromaDB (`langchain-chroma` / `chromadb`)
- **Framework**: LangChain (`langchain`, `langchain-community`, `langchain-text-splitters`)
- **Document Parsing**: `pypdf`, `tiktoken` (`cl100k_base`)
- **UI**: Streamlit

---

## 🚀 Setup & Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/mubashirbappi5/RAG-based-learning-project-CourseMate-AI-.git
   cd "CourseMate Ai"
   ```

2. **Create a virtual environment and install dependencies**
   ```powershell
   uv venv .venv
   uv pip install -r requirements.txt
   ```
   *(Or using `pip`: `python -m venv .venv`, activate it, and run `pip install -r requirements.txt`.)*

3. **Configure environment variables**
   Create a `.env` file in the project root:
   ```env
   GOOGLE_API_KEY=your_google_gemini_api_key_here
   ```

---

## 💻 Usage

### 1. Run the Streamlit Web App (Recommended)
```powershell
.venv\Scripts\streamlit.exe run app.py
```
Then open `http://localhost:8501` in your browser, upload your PDF(s) in the sidebar, and start asking questions.

### 2. Run the CLI Version
Build the local vector database from `document loaders/GRU.pdf`:
```powershell
.venv\Scripts\python.exe create_database.py
```
Start the interactive terminal Q&A:
```powershell
.venv\Scripts\python.exe main.py
```
