from dotenv import load_dotenv
from langchain_mistralai import ChatMistralAI
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_huggingface import HuggingFaceEmbeddings

load_dotenv()

embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True}
)

vectorstore = Chroma(
    persist_directory="Chroma_DB",
    embedding_function=embedding_model
)

retriever = vectorstore.as_retriever(
    search_type="mmr",
    search_kwargs={
        "k": 5,
        "fetch_k": 10,
        "lambda_mult": 0.5
        }   
    )

# LLM = ChatMistralAI(model = "mistral-small-2603")
LLM = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    temperature=0
)

prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are a helpful assistant. Answer questions using only "
        "the provided context. If the context does not contain "
        "the answer, respond with 'I don't know.'"
    ),
    ("human", "{context}\n\nQuestion: {question}")
])


print("Rag system created")
print("press 0 to exit")

while True:
    query = input("You :")
    if query  == "0":
        break
    docs = retriever.invoke(query)

    context = "\n\n".join(
    [
        f"Source: Page {doc.metadata.get('page', 0) + 1}\n"
        f"Content: {doc.page_content}"
        for doc in docs
    ]
)

    final_prompt = prompt.invoke(
        {
        "context": context,
        "question": query
        }
    )

    response = LLM.invoke(final_prompt)

    print(f"AI : {response.text}")

    print("\nSources:")

    for doc in docs:
        page = doc.metadata.get("page", 0) + 1
        print(f"- Atomic Habits.pdf, Page {page}")