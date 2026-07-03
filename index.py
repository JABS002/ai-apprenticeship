import chromadb
from sentence_transformers import SentenceTransformer

docs = [
  "Zelco offers a 45-day return window on all products.",
  "Returns must be unused and in original packaging.",
  "Refunds are processed within 5 business days.",
  "Contact support@zelco.com for return labels.",
  "Zelco standing desks come with a 5-year warranty."
]

model = SentenceTransformer('all-MiniLM-L6-v2')
embeddings = model.encode(docs).tolist()

client = chromadb.PersistentClient(path='./zelco_db')
collection = client.get_or_create_collection('zelco_docs')

collection.add(
  documents=docs,
  embeddings=embeddings,
  ids=[f'doc_{i}' for i in range(len(docs))]
)
print('Indexed', len(docs), 'documents')