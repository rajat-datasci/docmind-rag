import os
from dotenv import load_dotenv 
from langchain_unstructured import UnstructuredLoader
from langchain_mistralai import MistralAIEmbeddings
from langchain_chroma import Chroma

load_dotenv()

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
file_path = os.path.join(BASE_DIR, "..", "data", "sample_docs", "GRU.pdf")

loader = UnstructuredLoader(
    file_path=file_path,
    api_key=os.getenv("UNSTRUCTURED_API_KEY"),
    partition_via_api=True,
    chunking_strategy="by_title",
    max_characters=1500,
    new_after_n_chars=1200,
    combine_text_under_n_chars=300,
)

docs = loader.load()

embedding_model = MistralAIEmbeddings(model="mistral-embed-2312")

persist_directory = os.path.join(BASE_DIR, "..", "chroma_db")

vector_store = Chroma.from_documents(
    documents=docs,
    embedding=embedding_model,
    persist_directory=persist_directory
)