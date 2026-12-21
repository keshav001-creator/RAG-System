import hashlib
import tempfile

import streamlit as st
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import Chroma
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()


@st.cache_resource(show_spinner="Loading model (first time only)...")
def load_embeddings():
    from langchain_huggingface import HuggingFaceEmbeddings  # slow import, done only when needed

    return HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")


@st.cache_resource(show_spinner="Reading the book...")
def index_book(pdf_bytes):
    store = Chroma(
        collection_name="book_" + hashlib.md5(pdf_bytes).hexdigest(),
        embedding_function=load_embeddings(),
        persist_directory="Chroma_DB",
    )
    if store.get(limit=1)["ids"]:  # already saved: no need to read the PDF again
        return store

    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as f:
        f.write(pdf_bytes)
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
    store.add_documents(splitter.split_documents(PyPDFLoader(f.name).load()))
    return store


st.title("📖 Ask your book")
upload = st.file_uploader("Upload a PDF", type="pdf")

if upload:
    store = index_book(upload.getvalue())
    question = st.chat_input("Ask a question about the book")

    if question:
        st.chat_message("user").write(question)
        docs = store.max_marginal_relevance_search(question, k=3, fetch_k=10)
        context = "\n\n".join(d.page_content for d in docs)

        llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite", temperature=0)
        response = llm.invoke(
            "Answer using only this context. If the answer isn't there, "
            f"say 'I don't know.'\n\n{context}\n\nQuestion: {question}"
        )

        pages = sorted({d.metadata["page"] + 1 for d in docs})
        with st.chat_message("assistant"):
            st.write(response.text)
            st.caption(f"Sources: pages {', '.join(map(str, pages))}")