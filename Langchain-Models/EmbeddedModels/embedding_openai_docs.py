from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv

load_dotenv()

documents = [
    "Islamabad is the capital of Pakistan",
    "Karachi is the capital of Sindh",
    "Paris is the capital of France"
]

embeddings = OpenAIEmbeddings(model='text-embedding-3-large', dimensions=32)

result = embeddings.embed_documents(documents)

print(str(result))