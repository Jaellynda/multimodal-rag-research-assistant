"""New Covenant Research Intelligence — Streamlit app (this is the deployed entry point).

Run locally:  streamlit run frontend/new_covenant_v1.py
"""

import os
import sys
import tempfile

# Streamlit Community Cloud ships an old sqlite3; Chroma needs a newer one.
try:
    __import__("pysqlite3")
    sys.modules["sqlite3"] = sys.modules.pop("pysqlite3")
except ImportError:
    pass

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import streamlit as st  # noqa: E402

from backend.rag_logic import LLM_MODEL, RAGAssistant, default_embeddings, default_llm, format_sources  # noqa: E402

MAX_FILES = 5

st.set_page_config(page_title="New Covenant | Research Intelligence", layout="wide")
st.title("New Covenant Research Intelligence")
st.caption("Ask questions across your research papers. Every answer cites the file and page it came from.")

try:
    api_key = st.secrets.get("GROQ_API_KEY")
except Exception:  # no secrets.toml when running locally
    api_key = None
api_key = api_key or os.getenv("GROQ_API_KEY")
if not api_key:
    st.error("Add GROQ_API_KEY to Streamlit secrets or your environment to enable answers.")
    st.stop()


@st.cache_resource
def shared_embeddings():
    # The embedding model is read-only, so one copy is shared by every session.
    return default_embeddings()


@st.cache_resource
def shared_llm(key: str):
    return default_llm(key)


# One vector store per browser session, so different users' uploads never mix.
if "assistant" not in st.session_state:
    st.session_state.assistant = RAGAssistant(embeddings=shared_embeddings(), llm=shared_llm(api_key))
if "messages" not in st.session_state:
    st.session_state.messages = []
assistant: RAGAssistant = st.session_state.assistant

with st.sidebar:
    st.header("Document Center")
    uploaded_files = st.file_uploader(
        f"Upload research PDFs (max {MAX_FILES})", type="pdf", accept_multiple_files=True
    )

    if st.button("Index documents", type="primary"):
        if not uploaded_files:
            st.warning("Please upload at least one PDF.")
        elif len(uploaded_files) > MAX_FILES:
            st.error(f"Please limit uploads to {MAX_FILES} PDFs.")
        else:
            with st.spinner("Indexing..."):
                assistant.reset()
                with tempfile.TemporaryDirectory() as tmp:
                    paths, names = [], []
                    for f in uploaded_files:
                        path = os.path.join(tmp, os.path.basename(f.name))
                        with open(path, "wb") as out:
                            out.write(f.getvalue())
                        paths.append(path)
                        names.append(f.name)
                    try:
                        n_chunks = assistant.ingest_pdfs(paths, display_names=names)
                        st.success(f"Indexed {len(names)} document(s) into {n_chunks} passages.")
                    except ValueError as exc:
                        st.error(str(exc))

    if assistant.documents:
        st.markdown("**Indexed:**\n" + "\n".join(f"- {d}" for d in assistant.documents))

    mode = st.radio(
        "Mode",
        options=["answer", "compare"],
        format_func=lambda m: {"answer": "Answer a question", "compare": "Compare papers"}[m],
        help="Compare mode retrieves more passages and asks the model to contrast sources.",
    )

    if st.button("Clear chat"):
        st.session_state.messages = []
        st.rerun()

    st.divider()
    st.caption(
        f"Embeddings: all-MiniLM-L6-v2 (runs in the app) · Vector store: Chroma · LLM: {LLM_MODEL} on Groq. "
        "Retrieved passages are sent to Groq to generate answers."
    )

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])

if prompt := st.chat_input("Ask a question about your papers..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        if not assistant.is_ready:
            reply = "No documents indexed yet. Upload and index PDFs in the sidebar first."
            st.warning(reply)
        else:
            with st.spinner("Reading sources..."):
                result = assistant.ask(prompt, mode=mode)
            reply = f"{result['answer']}\n\n**Sources:** {format_sources(result['sources'])}"
            st.markdown(reply)
            with st.expander("Retrieved passages"):
                for p in result["passages"]:
                    st.markdown(f"**[{p['n']}] {p['source']}, p.{p['page']}**")
                    st.text(p["text"][:700])

    st.session_state.messages.append({"role": "assistant", "content": reply})
