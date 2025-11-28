from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings
import os

load_dotenv()

emd= GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-001",  
    dimension=32
)

result=emd.embed_query("What is the capital of France?")
print(result)