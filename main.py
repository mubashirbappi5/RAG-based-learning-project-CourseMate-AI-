from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

from langchain_community.document_loaders import TextLoader ,PyPDFLoader
from langchain_core.prompts import ChatPromptTemplate, SystemMessagePromptTemplate, HumanMessagePromptTemplate
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()  



template= ChatPromptTemplate.from_messages([
    SystemMessagePromptTemplate.from_template("You are a helpful assistant that summarizes the following text:"),
    HumanMessagePromptTemplate.from_template("{data}")
])



model = ChatGoogleGenerativeAI(model="gemini-3.1-flash-lite")

prompt = template.format_prompt(data=chunks)
response = model.invoke(prompt)

print(response.text)