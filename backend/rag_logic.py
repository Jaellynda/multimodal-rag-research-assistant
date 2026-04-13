import os
import shutil
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

class RAGAssistant:
    def __init__(self):
        # Using HuggingFace for Embeddings (Cloud Compatible)
        self.embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
        
        # Using Groq for the LLM (Cloud Compatible)
        # Note: Ensure GROQ_API_KEY is set in your environment variables
        self.llm = ChatGroq(
            temperature=0,
            model_name="llama-3.1-8b-instant"
        )
        self.db_path = "./chroma_db"

    def ingest_pdf(self, file_path):
        # Clear old database before fresh indexing (Production Fix)
        if os.path.exists(self.db_path):
            shutil.rmtree(self.db_path)

        loader = PyPDFLoader(file_path)
        # Increased overlap to 200 for better context continuity
        splits = RecursiveCharacterTextSplitter(
            chunk_size=1000, 
            chunk_overlap=200
        ).split_documents(loader.load())

        Chroma.from_documents(
            documents=splits, 
            embedding=self.embeddings, 
            persist_directory=self.db_path
        )

    def ask(self, question):
        if not os.path.exists(self.db_path):
            return "No documents indexed. Please upload files first."

        vectorstore = Chroma(
            persist_directory=self.db_path, 
            embedding_function=self.embeddings
        )
        # Pull more chunks (k=5) for better cross-document answers
        retriever = vectorstore.as_retriever(search_kwargs={"k": 5})

        template = """Answer the question based only on the context. 
        If the answer is not present, say you don't have enough information.
        
        Context:
        {context}

        Question: {question}"""
        
        prompt = ChatPromptTemplate.from_template(template)

        chain = (
            {"context": retriever, "question": RunnablePassthrough()}
            | prompt
            | self.llm
            | StrOutputParser()
        )
        
        # Get raw docs to extract citations
        retrieved_docs = retriever.invoke(question)
        sources = set([d.metadata.get("source", "Unknown").split('/')[-1] for d in retrieved_docs])
        
        answer = chain.invoke(question)
        return f"{answer}\n\nSources: {', '.join(sources)}"

    def compare(self, question):
        if not os.path.exists(self.db_path):
            return "No documents indexed. Please upload files first."

        vectorstore = Chroma(
            persist_directory=self.db_path, 
            embedding_function=self.embeddings
        )
        retriever = vectorstore.as_retriever(search_kwargs={"k": 8})
        
        comparison_template = """
        You are a research analyst. Compare and contrast the information found in the retrieved documents 
        to answer the user's research query. Highlight conflicting data points or unique perspectives 
        from different sources.

        Context:
        {context}

        Research Query: {question}
        """
        prompt = ChatPromptTemplate.from_template(comparison_template)
        
        chain = (
            {"context": retriever, "question": RunnablePassthrough()}
            | prompt
            | self.llm
            | StrOutputParser()
        )
        
        retrieved_docs = retriever.invoke(question)
        sources = set([d.metadata.get("source", "Unknown").split('/')[-1] for d in retrieved_docs])
        
        answer = chain.invoke(question)
        return f"{answer}\n\nSources: {', '.join(sources)}"
