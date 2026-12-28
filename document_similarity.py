from langchain_huggingface import HuggingFaceEmbeddings
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

embedding = HuggingFaceEmbeddings(model_name='sentence-transformers/all-MiniLM-L6-v2')

documents = [
    "Max Verstappen has won multiple Formula 1 World Championships.",
    "Lewis Hamilton has won seven Formula 1 World Championships, the most in Formula 1 history.",
    "Ferrari is one of the oldest and most successful teams in Formula 1.",
    "Charles Leclerc drives for Scuderia Ferrari.",
    "McLaren won the Formula 1 Constructors' Championship."
]

query = "Which Formula 1 driver holds the record for the most World Drivers' Championship titles?"

doc_embeddings = embedding.embed_documents(documents)
query_embedding = embedding.embed_query(query)

scores = cosine_similarity([query_embedding], doc_embeddings)

for i, doc in enumerate(documents):
    print(doc, "->", scores[0][i])

index = np.argmax(scores[0])
score = scores[0][index]

print(query)
print(documents[index])
print("Similarity score is: ", score)