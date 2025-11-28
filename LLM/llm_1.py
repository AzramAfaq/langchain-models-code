from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
import os

load_dotenv()

llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",  # Current stable model; alternatives: "gemini-2.5-pro" or "gemini-3-pro-preview" (preview only)
)

result = llm.invoke("What is the capital of France?")
print(result)