from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader

loader = DirectoryLoader(
    path=r'D:\Langchain\Document-Loaders\Books',
    glob='*.pdf',
    loader_cls=PyPDFLoader
)

docs = loader.load()

print(len(docs))

print(docs[325].page_content)

#Lazy Loader
docs = loader.lazy_load()

for document in docs:
    print(document.metadata)