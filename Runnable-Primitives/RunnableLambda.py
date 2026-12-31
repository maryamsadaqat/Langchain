from langchain_huggingface import ChatHuggingFace, HuggingFacePipeline
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableSequence, RunnableParallel, RunnablePassthrough, RunnableLambda
import os

os.environ['HF_HOME'] = 'D:/Langchain/huggingface_cache'

prompt = PromptTemplate(
    template='write a joke about {topic}',
    input_variables=['topic']
)

llm = HuggingFacePipeline.from_model_id(
    model_id="Qwen/Qwen2.5-1.5B-Instruct",
    task="text-generation",
    pipeline_kwargs=dict(
        temperature=0.5,
        max_new_tokens=100
    )
)

model = ChatHuggingFace(llm=llm)

parser = StrOutputParser()

joke_gen_chain = RunnableSequence(prompt, model, parser)

parallel_chain = {
    'joke': RunnablePassthrough(),
    'word_count' : RunnableLambda(lambda x:len(x.split()))
}

final_chain = RunnableSequence(joke_gen_chain, parallel_chain)

result = final_chain.invoke({'topic':'cricket'})

final_result = """{} \n word count - {}""".format(result['joke'], result['word_count'])

print(final_result)