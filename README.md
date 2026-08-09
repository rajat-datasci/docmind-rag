# DocMind — Chat With Your Documents

DocMind is a Retrieval-Augmented Generation (RAG) app that lets you upload one or more documents and ask questions about them in plain English. Answers are grounded strictly in the uploaded content — no hallucinated facts, no outside knowledge.

Built as a GenAI portfolio project to practice the full RAG pipeline: document parsing, structure-aware chunking, embeddings, vector search, and LLM-based answer generation.

## Features

- **Structure-aware chunking** via Unstructured (`by_title` strategy) — splits documents along real section boundaries instead of blind character counts
- **Multi-document support** — upload several files at once; they're merged into one searchable store, with each answer traceable back to its source file
- **MMR retrieval** — balances relevance and diversity so retrieved chunks aren't redundant
- **Grounded answers only** — the LLM is instructed to say "I don't have enough information" rather than guess
- **Adjustable chunking parameters** directly from the UI
- **Retrieved context viewer** — see exactly which chunks were used to answer each question

## Tech Stack

| Layer | Tool |
|---|---|
| LLM | Mistral (`ministral-14b-2512`) |
| Embeddings | Mistral (`mistral-embed-2312`) |
| Document parsing & chunking | Unstructured API |
| Vector store | Chroma |
| Orchestration | LangChain |
| UI | Streamlit |

## Architecture

```
Upload → Unstructured (parse + chunk) → Mistral Embeddings → Chroma Vector Store
       → MMR Retriever → Prompt Template (context + question) → Mistral LLM → Answer
```

## Project Structure

```
docmind-rag/
├── app/
│   └── docmind_app.py          # Streamlit app (main entry point)
├── data/
│   └── sample_docs/
│       └── GRU.pdf             # Sample document for quick testing
├── notebooks_or_scripts/
│   ├── create_database.py      # Original single-document CLI prototype
│   └── main.py                 # Original CLI RAG script
├── .env.example
├── requirements.txt
└── README.md
```

`notebooks_or_scripts/` holds the earlier single-document CLI version this project evolved from before becoming the multi-document Streamlit app in `app/`.

## Run Locally

**Requirements:** Python 3.13 (see `runtime.txt`)

1. Clone the repo:
   ```bash
   git clone https://github.com/rajat-datasci/docmind-rag.git
   cd docmind-rag
   ```

2. Create and activate a virtual environment:
   ```bash
   python -m venv venv

   # Windows
   venv\Scripts\activate

   # macOS/Linux
   source venv/bin/activate
   ```

3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

4. Copy `.env.example` to `.env` and add your API keys:
   ```
   MISTRAL_API_KEY=your-key-here
   UNSTRUCTURED_API_KEY=your-key-here
   ```

5. Run the app:
   ```bash
   streamlit run app/docmind_app.py
   ```

6. Upload a document (or use the sample in `data/sample_docs/`), click **Process Documents**, and start asking questions.

## Deployment

This app is deployed on **Streamlit Community Cloud**, pointed at `app/docmind_app.py` in this repo. API keys (`MISTRAL_API_KEY`, `UNSTRUCTURED_API_KEY`) are set via Streamlit Cloud's Secrets manager rather than a committed `.env` file.

🔗 [Live app](https://docmind-rag-bmkya2c4sjelxcfq9yhzpd.streamlit.app/)

> **Note:** This deployment runs on free-tier Mistral and Unstructured API accounts, which have strict rate limits. If a request fails (especially during document processing), please wait a moment and try again.

## Future Improvements

- Persistent chat history across questions
- Source citations inline with each answer, not just in the context viewer
- Support for larger documents via map-reduce summarization

## Author

Rajat — [GitHub](https://github.com/rajat-datasci)
