from dotenv import load_dotenv
from langchain_mistralai import ChatMistralAI
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_core.prompts import ChatPromptTemplate


load_dotenv()


data = PyPDFLoader("Document Loaders/Transformer Architecture.pdf")
docs = data.load()

# print(docs )

template = ChatPromptTemplate.from_messages(
    [
        ("system", "You are assistant who explains concepts clearly."),
        ("human", "{data}"),
    ]
)

model = ChatMistralAI(model = "mistral-small-2603")

prompt = template.format_prompt(data=docs[0].page_content)

result = model.invoke(prompt)

print(result)