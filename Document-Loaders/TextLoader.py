from langchain_community.document_loaders import TextLoader
from langchain_huggingface import ChatHuggingFace, HuggingFacePipeline
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
import os

os.environ['HF_HOME'] = 'D:/Langchain/huggingface_cache'

loader = TextLoader( r"D:\Langchain\Document-Loaders\cricket.txt", encoding='utf-8')

docs = loader.load()

llm = HuggingFacePipeline.from_model_id(
    model_id="Qwen/Qwen2.5-1.5B-Instruct",
    task="text-generation",
    pipeline_kwargs=dict(
        temperature=0.5,
        max_new_tokens=100
    )
)
model = ChatHuggingFace(llm=llm)

prompt = PromptTemplate(
    template='Write a summary for the following poem - \n {poem}',
    input_variables=['poem']
)

parser = StrOutputParser()

print (type(docs))

print (len(docs))

chain = prompt | model | parser

print(chain.invoke({'poem':docs[0].page_content}))