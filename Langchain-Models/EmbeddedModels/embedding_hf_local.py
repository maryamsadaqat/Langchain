from langchain_huggingface import HuggingFaceEmbeddings
import os

os.environ['HF_HOME'] = 'D:/Langchain-Models/huggingface_cache'

embeddings = HuggingFaceEmbeddings(model_name='sentence-transformers/all-MiniLM-L6-v2')

documents = [
    "Islamabad is the capital of Pakistan",
    "Karachi is the capital of Sindh",
    "Paris is the capital of France"
]

vector = embeddings.embed_documents(documents) 

print (str(vector))