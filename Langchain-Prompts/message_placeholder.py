from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

#chat template
chat_template = ChatPromptTemplate([
    ('system', 'You are an helpful customer support assistant'),
    MessagesPlaceholder(variable_name='chat_history'),
    ('human', '{query}')
])

chat_history = []
#Load chat history
with open(r'D:\Langchain\Langchain-Prompts\chat_history.txt', 'r') as f:
    chat_history = f.read()

#create prompt
prompt = chat_template.invoke({'chat_history':chat_history, 'query':"where is my refund"})

print (prompt)