from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import CharacterTextSplitter

data = TextLoader("document loaders/notes.txt")

docs = data.load()
print(docs[0].page_content)

text_splitter = CharacterTextSplitter(
     chunk_size=10, chunk_overlap=1 , separator=""
)

texts = text_splitter.split_text(docs[0].page_content)
print(len(texts))

for i in texts:
    print(i)
    print("--------------------------------------------------")