# New Covenant: Research Intelligence

![tests](https://github.com/Jaellynda/multimodal-rag-research-assistant/actions/workflows/tests.yml/badge.svg)

A research assistant that answers questions across several academic papers at once and **cites the file and page** behind every answer. It uses Retrieval-Augmented Generation (RAG): the model answers from passages retrieved from your PDFs rather than from memory.

**Live app:** https://multimodal-rag-research-assistant.streamlit.app/

<img width="3024" height="1624" alt="New Covenant app screenshot" src="https://github.com/user-attachments/assets/c5e04145-5899-49b3-9d41-9269b7f30039" />

## Why

LLMs write convincing text even when they're wrong. For research work, an answer is only useful if you can check where it came from. This project limits the model to retrieved passages, numbers those passages, asks the model to cite them, and shows the passages next to the answer so the reader can verify every claim.

## Features

- **Multi-document Q&A:** upload up to 5 PDFs and ask questions across all of them.
- **Compare mode:** retrieves more passages and asks the model to set out agreements, conflicts, and perspectives unique to one paper.
- **Page-level citations:** each answer lists `file (p. N)` and includes an expandable panel with the exact passages used.
- **Refuses to guess:** if the passages don't contain the answer, the model is instructed to say so.
- **Per-session isolation:** each browser session gets its own in-memory vector store, so one user's uploads never show up in another user's answers.

## How it works

```
PDF ─► PyPDFLoader (one Document per page)
    ─► RecursiveCharacterTextSplitter (1000 chars, 200 overlap)
    ─► all-MiniLM-L6-v2 embeddings (384-d, computed locally)
    ─► Chroma vector store

Question ─► top-k similar chunks (k=5 answer, k=8 compare)
         ─► numbered passages + prompt ─► Llama 3.1 8B (Groq) ─► answer [n] + sources
```

All the RAG logic lives in one module, [`backend/rag_logic.py`](backend/rag_logic.py), shared by the Streamlit app and the REST API. Retrieval runs once per question, and the same passages feed both the prompt and the citation list, so the sources shown are exactly what the model saw.

**Privacy note:** embeddings are computed inside the app, but the retrieved passages and your question are sent to [Groq](https://groq.com) to generate the answer. Don't upload documents you can't share with a third-party API.

## Project structure

```
backend/
  rag_logic.py         # Core pipeline: ingest, retrieve, prompt, cite
  main.py              # FastAPI service (upload / query / reset)
frontend/
  new_covenant_v1.py   # Streamlit app (deployed version, self-contained)
  app.py               # Streamlit client that talks to the FastAPI service
tests/
  test_rag_logic.py    # Runs the pipeline with fake embeddings + fake LLM
```

## Run locally

```bash
pip install -r requirements.txt
export GROQ_API_KEY=...            # free key from console.groq.com
streamlit run frontend/new_covenant_v1.py
```

Or run as an API plus a thin client:

```bash
uvicorn backend.main:app --reload
streamlit run frontend/app.py
```

API docs are at `http://127.0.0.1:8000/docs`.

## Tests

```bash
pytest -q
```

The tests run the full ingest → retrieve → prompt → cite path with LangChain's fake embedding and chat models, so they need no API key or model download. GitHub Actions runs them on every push.

## Tech stack

Python · LangChain (LCEL) · Chroma · Hugging Face sentence-transformers · Groq (Llama 3.1 8B Instant) · Streamlit · FastAPI

## What I learned

- Composing retrieval and generation with LCEL, and why retrieving once and reusing the result keeps citations honest.
- Managing vector-store lifetime in a multi-user web app, where a shared on-disk store leaks data between users.
- Prompting for grounded answers: numbered passages, explicit citation format, and an explicit "not enough information" fallback.

## Roadmap

- **Multimodal:** extract figures and tables and describe them with a vision-language model so charts become searchable. Today the pipeline is text-only.
- **Evaluation:** a small benchmark of questions with known answer pages to measure retrieval recall and citation accuracy.
- **Local inference option:** an Ollama backend so documents never leave the machine.

## License

[MIT](LICENSE)
