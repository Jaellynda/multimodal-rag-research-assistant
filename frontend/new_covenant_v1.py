__import__('pysqlite3')
import sys
import os
import shutil # Needed for clearing the DB
sys.modules['sqlite3'] = sys.modules.pop('pysqlite3')

import streamlit as st
from langchain_groq import ChatGroq
from langchain_community.document_loaders import PyPDFLoader
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

# 1. Page Config
st.set_page_config(page_title="New Covenant | Research Intelligence", layout="wide")
st.title("New Covenant Research Intelligence")

# 2. Access the Secret Key
if "GROQ_API_KEY" in st.secrets:
    GROQ_API_KEY = st.secrets["GROQ_API_KEY"]
else:
    st.error("Please add GROQ_API_KEY to your Streamlit Secrets!")
    st.stop()

# 3. Initialize Models
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
llm = ChatGroq(
    temperature=0,
    groq_api_key=GROQ_API_KEY,
    model_name="llama-3.1-8b-instant"
)

# 4. Sidebar for Uploads + Info Panel
with st.sidebar:
    st.header("Document Center")
    
    # PDF limit validation (Max 5)
    uploaded_files = st.file_uploader(
        "Upload Research PDFs (Max 5)",
        type="pdf",
        accept_multiple_files=True
    )

    if st.button("Index Documents"):
        if uploaded_files:
            if len(uploaded_files) > 5:
                st.error("Please limit uploads to 5 PDFs.")
            else:
                with st.spinner("Clearing old data and indexing new research..."):
                    # FIX 1: Clear old Chroma DB for a fresh session
                    if os.path.exists("./chroma_db"):
                        shutil.rmtree("./chroma_db")
                    
                    if not os.path.exists("temp"):
                        os.makedirs("temp")

                    all_docs = []
                    for f in uploaded_files:
                        path = f"temp/{f.name}"
                        with open(path, "wb") as file:
                            file.write(f.getvalue())

                        loader = PyPDFLoader(path)
                        all_docs.extend(loader.load())
                        os.remove(path)

                    # FIX: Increased overlap for better context (100 -> 200)
                    splits = RecursiveCharacterTextSplitter(
                        chunk_size=1000,
                        chunk_overlap=200
                    ).split_documents(all_docs)

                    Chroma.from_documents(
                        documents=splits,
                        embedding=embeddings,
                        persist_directory="./chroma_db"
                    )
                    st.success(f"Indexed {len(uploaded_files)} documents successfully!")
        else:
            st.warning("Please upload at least one PDF.")

    if st.button("Clear Chat History"):
        st.session_state.messages = []
        st.rerun()

    st.divider()
    st.info("Currently processing PDFs using Llama 3.1 & ChromaDB.")

# 5. Chat Interface
if "messages" not in st.session_state:
    st.session_state.messages = []

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])

if prompt := st.chat_input("Ask a cross-document query..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        if os.path.exists("./chroma_db"):
            with st.spinner("Analyzing sources..."):
                vectorstore = Chroma(
                    persist_directory="./chroma_db",
                    embedding_function=embeddings
                )
                
                # FIX 3: Get sources and build stronger prompt
                retriever = vectorstore.as_retriever(search_kwargs={"k": 5})
                
                # Stronger Prompt to prevent hallucination
                template = """You are a professional research assistant. 
                Answer the question strictly using the provided context. 
                If the answer is not in the context, say 'I don't have enough information in the current documents.'
                
                Context:
                {context}

                Question: {question}
                """
                prompt_tmpl = ChatPromptTemplate.from_template(template)

                chain = (
                    {"context": retriever, "question": RunnablePassthrough()}
                    | prompt_tmpl
                    | llm
                    | StrOutputParser()
                )

                response = chain.invoke(prompt)
                
                # CITATION LOGIC: Extract unique source names
                retrieved_docs = retriever.invoke(prompt)
                sources = set([d.metadata.get("source", "Unknown").split('/')[-1] for d in retrieved_docs])
                
                full_response = f"{response}\n\n**Sources:** {', '.join(sources)}"
                st.markdown(full_response)
        else:
            full_response = "The database is empty. Please upload and index documents first."
            st.warning(full_response)

        st.session_state.messages.append({"role": "assistant", "content": full_response})
