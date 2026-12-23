from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Load PDF
data = PyPDFLoader("document loaders/GRU.pdf")
docs = data.load()

print("Total Pages:", len(docs))

# Token-based Recursive Splitter
text_splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
    encoding_name="cl100k_base",
    chunk_size=100,
    chunk_overlap=20
)

# Split documents
texts = text_splitter.split_documents(docs)

print("Total Chunks:", len(texts))

# for i, chunk in enumerate(texts):
#     print(f"\nChunk {i+1}")
#     print(chunk.page_content)
#     print("Metadata:", chunk.metadata)