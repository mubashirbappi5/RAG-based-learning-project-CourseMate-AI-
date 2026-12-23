from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

from langchain_community.document_loaders import TextLoader ,PyPDFLoader
from langchain_core.prompts import ChatPromptTemplate, SystemMessagePromptTemplate, HumanMessagePromptTemplate


load_dotenv()  
# data = TextLoader("document loaders/notes.txt")
# data = TextLoader("document loaders/GRU.pdf")
data = PyPDFLoader("document loaders/GRU.pdf")
docs = data.load()

template= ChatPromptTemplate.from_messages([
    SystemMessagePromptTemplate.from_template("You are a helpful assistant that summarizes the following text:"),
    HumanMessagePromptTemplate.from_template("{data}")
])



model = ChatGoogleGenerativeAI(model="gemini-3.1-flash-lite")

prompt = template.format_prompt(data=docs)
response = model.invoke(prompt)

print(response.text)