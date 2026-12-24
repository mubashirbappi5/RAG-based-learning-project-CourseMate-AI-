from langchain_community.vectorstores import Chroma

from langchain_google_genai import GoogleGenerativeAIEmbeddings
from dotenv import load_dotenv
load_dotenv()

from langchain_core.documents import Document


docs =[
    Document(page_content="ai is a field of computer science.", metadata={"source": "doc1"}),
    Document(page_content="agi stands for artificial general intelligence.", metadata={"source": "doc2"}),
    Document(page_content="mllm stands for large language model.", metadata={"source": "doc3"})
]

embedding_model = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")

vectorstore = Chroma.from_documents(
docs, embedding_model, persist_directory="chroma_db"
)



result = vectorstore.similarity_search("what is ai?", k=2)

for i in result:
    print(i.page_content)

retriever = vectorstore.as_retriever()    
docs = retriever.invoke("explain what is ai?")

for i in docs:
    print(i.page_content)