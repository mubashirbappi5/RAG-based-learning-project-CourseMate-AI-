from langchain_arxiv import ArxivRetriever

retriever = ArxivRetriever(
    k=3
)

docs = retriever.invoke("quantum computing")

for i, doc in enumerate(docs):
    print(f"Document {i+1}:")
    print(f"Title: {doc.metadata.get('title')}")
    print(f"Authors: {doc.metadata.get('authors')}")
    print(f"Abstract: {doc.page_content}")
    print(f"URL: {doc.metadata.get('url')}")
    print("-" * 40)