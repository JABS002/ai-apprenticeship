# AI Apprenticeship Projects

AI integration projects built during my apprenticeship track.

## Projects

### Zelco RAG System
A document Q&A chatbot that answers questions from real policy documents using RAG (Retrieval-Augmented Generation). Built with ChromaDB, sentence-transformers, and Groq API.

### Tool-Calling Agent
An agent that decides whether to search documents or answer directly based on the user's question.

### FastAPI Backend
REST API wrapping the RAG pipeline — accessible via HTTP from any system.

## Stack
Python, FastAPI, ChromaDB, sentence-transformers, Groq API, OpenAI SDK

## Setup
1. Clone this repo
2. Run: pip install -r requirements.txt
3. Create a .env file and add: GROQ_API_KEY=your-key-here
4. Index documents: python index.py
5. Start the API: python -m uvicorn main:app --reload