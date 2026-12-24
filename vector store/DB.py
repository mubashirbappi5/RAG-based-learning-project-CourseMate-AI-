from langchain_community.vectorstores import Chroma

from langchain_google_genai import GoogleGenerativeAIEmbeddings
from dotenv import load_dotenv
load_dotenv()

from langchain_core.documents import Document


docs =[
    Document(page_content="This is the first document.", metadata={"source": "doc1"}),
    Document(page_content="This is the second document.", metadata={"source": "doc2"}),
    Document(page_content="This is the third document.", metadata={"source": "doc3"})
]

embedding_model = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")

vectorstore = Chroma.from_documents(
docs, embedding_model, persist_directory="chroma_db"
)



result = vectorstore.similarity_search("what is the second document?", k=2)

for i in result:
    print(i.page_content)


