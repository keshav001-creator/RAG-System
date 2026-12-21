# 📚 AI-Powered PDF RAG System

An interactive **Retrieval-Augmented Generation (RAG)** application that allows users to upload PDF documents and ask questions about their content using Large Language Models (LLMs).

The application combines semantic search, vector embeddings, and LLM-based generation to provide context-aware answers grounded in the uploaded documents.

## 🚀 Live Demo

**Try the application:** [Click Here](https://rag-system-9vtdvmwrte9uwoqgbatgmy.streamlit.app/)

Upload a PDF, ask questions about its content, and receive AI-generated answers with source-page references.

## ✨ Features

- 📄 **PDF Processing:** Extracts text and metadata from uploaded PDF documents using PyPDF.
- ✂️ **Intelligent Text Chunking:** Splits extracted documents into smaller chunks using Recursive Character Text Splitter.
- 🧠 **Local Embeddings:** Generates semantic embeddings using Hugging Face's `all-MiniLM-L6-v2` model.
- 🗄️ **Vector Storage:** Stores document embeddings and metadata in ChromaDB.
- 🔍 **Contextual Retrieval:** Uses Maximal Marginal Relevance (MMR) to retrieve relevant and diverse document chunks.
- 🤖 **LLM Integration:** Uses Google Gemini to generate natural-language responses.
- 📌 **Source Attribution:** Displays source-page references associated with retrieved chunks.
- 💻 **Interactive UI:** Provides an easy-to-use interface built with Streamlit.

## 🏗️ System Architecture

```text
                   User
                    |
                    v
            Streamlit Interface
                    |
                    v
               Upload PDF
                    |
                    v
              PyPDFLoader
                    |
                    v
             Text Extraction
                    |
                    v
       Recursive Character Text Splitter
                    |
                    v
               Text Chunks
                    |
                    v
          Hugging Face Embeddings
                    |
                    v
                ChromaDB
             (Vector Storage)


              User Question
                    |
                    v
             Query Embedding
                    |
                    v
             MMR Retrieval
                    |
                    v
          Relevant Document Chunks
                    |
                    v
             Context + Query
                    |
                    v
               Gemini LLM
                    |
                    v
            Generated
