from langchain_community.document_loaders import WebBaseLoader

url = "https://www.mubashirbappi.live/"
data = WebBaseLoader(url)

docs = data.load()
print(len(docs))