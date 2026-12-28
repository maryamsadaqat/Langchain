from langchain_core.prompts import ChatPromptTemplate

chat_template = ChatPromptTemplate([
    ('system', 'You are a helpful {domain} Expert.'),
    ('human', 'Explain this {topic}')
])
prompt = chat_template.invoke({'domain': 'cricket', 'topic': 'not out'})

print (prompt)