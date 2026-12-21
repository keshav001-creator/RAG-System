from dotenv import load_dotenv
from langchain_community.vectorstores import Chroma
from langchain_mistralai import ChatMistralAI
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings

load_dotenv()

# load document

data = PyPDFLoader("Document Loaders/Atomic habits.pdf")
docs = data.load()


# split document into chunks

splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000, 
    chunk_overlap=100
)

chunks = splitter.split_documents(docs)


# create embeddings and store in vectorstore
embeddings_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True}
)

vectorstore = Chroma.from_documents(
    chunks,   #pass the chunks of the document as input
    embeddings_model,   #Chroma uses the embedding model you supplied to convert each chunk into a numerical vector
    persist_directory="Chroma_DB"   #Stores those vectors(embeddings) along with the original text and metadata in ChromaDB
)
