import json
import chromadb
from sentence_transformers import SentenceTransformer
from openai import OpenAI
from dotenv import load_dotenv
from fastapi import FastAPI
from pydantic import BaseModel
import os

load_dotenv()

# Load once at startup — outside any function
embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
db_client = chromadb.PersistentClient(path='./zelco_db')
collection = db_client.get_collection('zelco_docs')
llm = OpenAI(
    api_key=os.getenv("GROQ_API_KEY"),
    base_url="https://api.groq.com/openai/v1"
)

# FastAPI app
app = FastAPI()

# Define what the incoming request must look like
class Question(BaseModel):
    text: str

# The search function
def search_docs(query):
    query_embedding = embedding_model.encode([query]).tolist()
    results = collection.query(query_embeddings=query_embedding, n_results=2)
    return "\n".join(results['documents'][0])

# The endpoint — POST /ask
@app.post("/ask")
def ask(question: Question):
    context = search_docs(question.text)
    response = llm.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {"role": "system", "content": f"Answer only from this context:\n{context}"},
            {"role": "user", "content": question.text}
        ]
    )
    return {
        "question": question.text,
        "context": context,
        "answer": response.choices[0].message.content
    }

# A simple health check endpoint
@app.get("/")
def root():
    return {"status": "Zelco RAG API is running"}