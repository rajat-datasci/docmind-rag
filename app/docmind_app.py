import os
import tempfile
from dotenv import load_dotenv
import streamlit as st
from langchain_unstructured import UnstructuredLoader
from langchain_mistralai import MistralAIEmbeddings, ChatMistralAI
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableParallel, RunnableLambda, RunnablePassthrough

load_dotenv()

st.set_page_config(page_title="DocMind — Ask Your Documents", page_icon="📚", layout="wide")

# ---------------- Styling ----------------
st.markdown("""
<style>
    .main-title {
        font-size: 42px;
        font-weight: 700;
        margin-bottom: 0;
    }
    .subtitle {
        color: #9aa0a6;
        font-size: 16px;
        margin-top: 4px;
        margin-bottom: 30px;
    }
    .chat-bubble-user {
        background-color: #2b313e;
        padding: 12px 16px;
        border-radius: 12px;
        margin-bottom: 10px;
    }
    .chat-bubble-ai {
        background-color: #1e2530;
        padding: 12px 16px;
        border-radius: 12px;
        margin-bottom: 10px;
        border-left: 3px solid #E3AC4F;
    }
    .status-pill {
        display: inline-block;
        padding: 4px 12px;
        border-radius: 999px;
        font-size: 12px;
        font-weight: 600;
    }
    .status-ready { background-color: rgba(76, 175, 80, 0.15); color: #4CAF50; }
    .status-empty { background-color: rgba(255, 152, 0, 0.15); color: #FF9800; }
</style>
""", unsafe_allow_html=True)

# ---------------- Session State ----------------
if "vector_store" not in st.session_state:
    st.session_state.vector_store = None
if "processed_file" not in st.session_state:
    st.session_state.processed_file = None

# ---------------- Sidebar: Upload & Process ----------------
with st.sidebar:
    st.markdown("### 📤 Upload Documents")
    uploaded_files = st.file_uploader(
        "Choose one or more files",
        type=["pdf", "docx", "txt", "pptx", "csv", "html"],
        accept_multiple_files=True,
        help="Upload one or more documents — all of them are chunked, embedded, and merged into one searchable store."
    )

    max_characters = st.slider("Max characters per chunk", 500, 3000, 1500, step=100)
    new_after_n_chars = st.slider("Soft chunk target", 400, 2500, 1200, step=100)
    combine_text_under_n_chars = st.slider("Merge chunks smaller than", 50, 500, 300, step=50)

    process_clicked = st.button("⚙️ Process Documents", use_container_width=True)

    if process_clicked:
        if not uploaded_files:
            st.warning("Please upload at least one file first.")
        else:
            with st.spinner("Loading, chunking, and embedding your documents..."):
                all_docs = []

                for uploaded_file in uploaded_files:
                    # Save each uploaded file to a temp path so UnstructuredLoader can read it
                    suffix = os.path.splitext(uploaded_file.name)[1]
                    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp_file:
                        tmp_file.write(uploaded_file.getvalue())
                        tmp_path = tmp_file.name

                    loader = UnstructuredLoader(
                        file_path=tmp_path,
                        api_key=os.getenv("UNSTRUCTURED_API_KEY"),
                        partition_via_api=True,
                        chunking_strategy="by_title",
                        max_characters=max_characters,
                        new_after_n_chars=new_after_n_chars,
                        combine_text_under_n_chars=combine_text_under_n_chars,
                    )

                    docs = loader.load()

                    # Tag each chunk with its source file so retrieved
                    # context can still be traced back after merging
                    for doc in docs:
                        doc.metadata["source_file"] = uploaded_file.name

                    all_docs.extend(docs)
                    os.remove(tmp_path)

                embedding_model = MistralAIEmbeddings(model="mistral-embed-2312")

                # Fresh in-memory Chroma instance per processing run, built from
                # ALL uploaded files merged together into one shared store
                vector_store = Chroma.from_documents(
                    documents=all_docs,
                    embedding=embedding_model
                )

                st.session_state.vector_store = vector_store
                st.session_state.processed_file = ", ".join(f.name for f in uploaded_files)

            st.success(f"Processed {len(uploaded_files)} document(s) into {len(all_docs)} chunks.")

    st.markdown("---")
    if st.session_state.vector_store is not None:
        st.markdown(
            f'<span class="status-pill status-ready">● Ready</span> &nbsp; {st.session_state.processed_file}',
            unsafe_allow_html=True
        )
    else:
        st.markdown('<span class="status-pill status-empty">● No documents loaded</span>', unsafe_allow_html=True)

    if st.session_state.vector_store is not None:
        if st.button("🗑️ Clear Session", use_container_width=True):
            st.session_state.vector_store = None
            st.session_state.processed_file = None
            st.rerun()

# ---------------- Main Area ----------------
st.markdown('<p class="main-title">📚 DocMind</p>', unsafe_allow_html=True)
st.markdown('<p class="subtitle">Upload a document, then ask it anything — answers are grounded strictly in what it contains.</p>', unsafe_allow_html=True)

if st.session_state.vector_store is None:
    st.info("👈 Upload and process a document from the sidebar to get started.")
else:
    retriever = st.session_state.vector_store.as_retriever(
        search_type="mmr",
        search_kwargs={"k": 2, "fetch_k": 8}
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

    query = st.text_input("Ask something about your document:")
    ask_clicked = st.button("Ask", use_container_width=True)

    if ask_clicked:
        if not query.strip():
            st.warning("Please enter a question first.")
        else:
            with st.spinner("Thinking..."):
                response = rag_chain.invoke(query)

                # Retrieved separately so the context viewer below can show
                # chunk-by-chunk source attribution (the chain above only
                # returns the final LLM response, not the intermediate docs)
                docs = retriever.invoke(query)

            st.markdown(f'<div class="chat-bubble-user">🧑 {query}</div>', unsafe_allow_html=True)
            st.markdown(f'<div class="chat-bubble-ai">🤖 {response.content}</div>', unsafe_allow_html=True)

            with st.expander("🔍 View retrieved context"):
                for i, doc in enumerate(docs):
                    source = doc.metadata.get("source_file", "Unknown source")
                    st.markdown(f"**Chunk {i+1}** — _{source}_")
                    st.write(doc.page_content)
                    st.markdown("---")