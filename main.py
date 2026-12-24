from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate, SystemMessagePromptTemplate, HumanMessagePromptTemplate
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import Chroma
load_dotenv()  

embedding_model = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")

vectostore = Chroma(persist_directory="chroma_db", embedding_function=embedding_model)


retriever = vectostore.as_retriever(
    search_type="mmr", search_kwargs={"k": 3, "fetch_k": 10, "lambda_mult": 0.5}
)

template= ChatPromptTemplate.from_messages([
    SystemMessagePromptTemplate.from_template("You are a helpful assistant . use only the provded data to answer the question. if you don't know the answer, just say that you don't know, don't try to make up an answer."),
    HumanMessagePromptTemplate.from_template("{question}\n\n{context}")
])



model = ChatGoogleGenerativeAI(model="gemini-3.1-flash-lite")


while True:
    query = input("Enter your question (or 'exit' to quit): ")
    if query.lower() == 'exit':
        break

    docs = retriever.invoke(query)
    chunks = "\n".join([doc.page_content for doc in docs])

    prompt = template.format_prompt(question=query, context=chunks)
    response = model.invoke(prompt)

    print(response.text)