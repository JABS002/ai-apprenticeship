import json
import chromadb
from sentence_transformers import SentenceTransformer
from openai import OpenAI
from dotenv import load_dotenv
import os

load_dotenv()

# Load everything once at the top
model = SentenceTransformer('all-MiniLM-L6-v2')
client = chromadb.PersistentClient(path='./zelco_db')
collection = client.get_collection('zelco_docs')
llm = OpenAI(
    api_key=os.getenv("GROQ_API_KEY"),
    base_url="https://api.groq.com/openai/v1"
)

# The actual search function your code will run
def search_zelco_docs(query):
    query_embedding = model.encode([query]).tolist()
    results = collection.query(query_embeddings=query_embedding, n_results=2)
    return "\n".join(results['documents'][0])

# Tool definition — what the model reads to decide when to use it
tools = [{
    "type": "function",
    "function": {
        "name": "search_zelco_docs",
        "description": "Search Zelco support documents for information about products, returns, warranties, and policies",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "The search query to look up in the documents"
                }
            },
            "required": ["query"]
        }
    }
}]

# Agent loop
def run_agent(user_question):
    messages = [
        {"role": "system", "content": "You are a helpful Zelco support agent. Use the search tool for product and policy questions. Answer simple questions directly."},
        {"role": "user", "content": user_question}
    ]

    response = llm.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=messages,
        tools=tools
    )

    if response.choices[0].finish_reason == "tool_calls":
        # Model decided to use a tool
        tool_call = response.choices[0].message.tool_calls[0]
        query = json.loads(tool_call.function.arguments)["query"]

        print(f"Tool called: search_zelco_docs('{query}')")

        results = search_zelco_docs(query)
        print(f"Retrieved: {results}")

        # Pass result back to model
        messages.append(response.choices[0].message)
        messages.append({
            "role": "tool",
            "content": results,
            "tool_call_id": tool_call.id
        })

        # Get final answer
        final = llm.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=messages
        )
        print(f"Answer: {final.choices[0].message.content}")

    else:
        # Model answered directly
        print(f"Direct answer: {response.choices[0].message.content}")


# Test both cases
print("--- Test 1: Policy question ---")
run_agent("What is Zelco's return policy?")

print("\n--- Test 2: Simple question ---")
run_agent("What is 2 + 2?")