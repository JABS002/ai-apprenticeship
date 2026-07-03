from openai import OpenAI
from dotenv import load_dotenv
import os

load_dotenv()





client = OpenAI(
    api_key=os.getenv("GROQ_API_KEY"),
    base_url="https://api.groq.com/openai/v1/"
)

response = client.chat.completions.create(
    model="llama-3.3-70b-versatile",
    messages=[
        {"role": "system", "content": "You are a support agent for Zelco. Answer ONLY using the policy below. If the answer is not in the policy, say 'I don't have that information.' Reply in 1-2 sentences only.Zelco offers a 45-day return window on all products. Returns must be unused and in original packaging. Refunds are processed within 5 business days. "},   
        {"role": "user", "content": "What is the basic per hour rate of a systems engineer?"}
    ]
)
print(response.choices[0].message.content)