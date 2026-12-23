from langchain_community.document_loaders import PyPDFLoader

data = PyPDFLoader("document loaders/GRU.pdf")
docs = data.load()

print(docs)
print(len(docs))

print("last page content:", docs[-1].page_content)