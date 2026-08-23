import os
from dotenv import load_dotenv 
from langchain_mistralai import ChatMistralAI
from langchain_mistralai import MistralAIEmbeddings
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableParallel, RunnableLambda, RunnablePassthrough

load_dotenv()

embedding_model = MistralAIEmbeddings(
    model="mistral-embed-2312"
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
persist_directory = os.path.join(BASE_DIR, "..", "chroma_db")

vector_store = Chroma(
    persist_directory=persist_directory,
    embedding_function=embedding_model
)

retriever = vector_store.as_retriever(
    search_type="mmr",
    search_kwargs={
        "k":2,
        "fetch_k": 8
    }
)

llm = ChatMistralAI(
    model_name="ministral-14b-2512",
    temperature=0.5 
)

prompt = ChatPromptTemplate.from_messages([
    ("system", """You are a helpful assistant answering questions about a document.
    Use ONLY the provided context to answer the question.
    If the answer is not present in the context, say "I don't have enough information in the document to answer that."
    Do not make up information.
    Keep answers concise and directly relevant to the question, using 2-4 sentences unless more detail is explicitly requested.

    Context:
    {context}"""),
    ("human", "{question}")
])

def format_docs(docs):
    return "\n\n".join([doc.page_content.strip() for doc in docs])

rag_chain = RunnableParallel({
    "context": retriever | RunnableLambda(format_docs),
    "question": RunnablePassthrough()
}) | prompt | llm

print("\n-------- RAG SYSTEM CREATED --------")
print("\n--------Press 0 to exit--------")

while True:
    print("\n\n")
    query = input("You : ")

    if query == "0":
        break

    response = rag_chain.invoke(query)
    print(f"\nAI: {response.content}")
