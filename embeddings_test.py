from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

model = SentenceTransformer('all-MiniLM-L6-v2')

sentences = [
    'I want a refund',
    'What is your return policy?',
    'How do I cook pasta?'
]

embeddings = model.encode(sentences)
similarity = cosine_similarity(embeddings)
print(similarity)