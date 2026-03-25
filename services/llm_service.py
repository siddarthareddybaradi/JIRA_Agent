import os
from langchain_google_genai import ChatGoogleGenerativeAI


def get_llm(temperature: float = 0) -> ChatGoogleGenerativeAI:
    """Returns a configured Gemini LLM instance (LangChain-compatible)."""

    return ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        google_api_key=os.getenv("GOOGLE_API_KEY"),
        temperature=temperature,
        max_output_tokens=2048, 
        timeout=60,               
        max_retries=2,            
    )