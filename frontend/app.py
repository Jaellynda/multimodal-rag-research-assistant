"""Thin Streamlit client for the FastAPI backend (backend/main.py).

Start the API first:   uvicorn backend.main:app
Then:                  streamlit run frontend/app.py

For the self-contained version (no separate API), use frontend/new_covenant_v1.py.
"""

import os

import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")

st.set_page_config(page_title="New Covenant | Research Intelligence", layout="wide")

with st.sidebar:
    st.header("Research Workspace")
    uploaded_files = st.file_uploader("Upload PDFs", type="pdf", accept_multiple_files=True)
    if st.button("Index documents"):
        if not uploaded_files:
            st.warning("Please upload files first.")
        for file in uploaded_files or []:
            with st.spinner(f"Indexing {file.name}..."):
                r = requests.post(f"{API_URL}/upload", files={"file": (file.name, file.getvalue())}, timeout=300)
                if r.ok:
                    st.success(f"{file.name}: {r.json()['chunks']} passages")
                else:
                    st.error(f"{file.name}: {r.json().get('detail', r.text)}")
    mode = st.radio("Mode", ["answer", "compare"])

st.title("New Covenant Research Assistant")

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if prompt := st.chat_input("Ask a cross-document research question..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Synthesizing..."):
            try:
                res = requests.post(f"{API_URL}/query", json={"question": prompt, "mode": mode}, timeout=120)
                res.raise_for_status()
                data = res.json()
                sources = ", ".join(f"{s['source']} p.{s['page']}" for s in data["sources"])
                answer = f"{data['answer']}\n\n**Sources:** {sources or 'none'}"
            except requests.RequestException as exc:
                answer = f"Could not reach the API at {API_URL}: {exc}"
        st.markdown(answer)
        st.session_state.messages.append({"role": "assistant", "content": answer})
