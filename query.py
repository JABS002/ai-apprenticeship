import chromadb
from sentence_transformers import SentenceTransformer
from openai import OpenAI
from dotenv import load_dotenv
import os

load_dotenv()
model = SentenceTransformer('all-MiniLM-L6-v2')
client = chromadb.PersistentClient(path='./zelco_db')
collection = client.get_collection('zelco_docs')
llm = OpenAI(api_key=os.getenv('GROQ_API_KEY'), base_url='https://api.groq.com/openai/v1')

query = 'After how long will II receive my gwala back?'
q_emb = model.encode([query]).tolist()
results = collection.query(query_embeddings=q_emb, n_results=2)
context = ''.join(results['documents'][0])
print('CONTEXT:', context)

system_msg = f"Answer only from this context:\n{context}"

response = llm.chat.completions.create(
    model='llama-3.3-70b-versatile',
    messages=[
        {"role": "system", "content": system_msg},
        {"role": "user", "content": query}
    ]
)
print(response.choices[0].message.content)