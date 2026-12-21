from langchain_community.vectorstores import Chroma
from langchain_mistralai import MistralAIEmbeddings  #embedding model import
from langchain_huggingface import HuggingFaceEmbeddings
from dotenv import load_dotenv

load_dotenv()

from langchain_core.documents import Document

docs = [
    Document(page_content="This is the first document."),
    Document(page_content="This is the second document."),
    Document(page_content="This is the third document.")
]


# embeddings = MistralAIEmbeddings(model="mistral-embed")

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True}
)

vectorstore = Chroma.from_documents(
    docs, 
    embeddings, 
    persist_directory="Chroma_DB"
)

result = vectorstore.similarity_search("first document", k=1)

for doc in result:
    print(doc)