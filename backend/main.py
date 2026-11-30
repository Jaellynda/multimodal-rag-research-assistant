"""Optional REST API over the same RAG core.

Run from the repo root:  uvicorn backend.main:app --reload
"""

import os
import tempfile

from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel, Field

from .rag_logic import RAGAssistant

app = FastAPI(title="New Covenant Research API")
assistant = RAGAssistant(persist_directory=os.getenv("CHROMA_DIR", "chroma_db"))


class Question(BaseModel):
    question: str = Field(..., min_length=1)
    mode: str = Field("answer", pattern="^(answer|compare)$")


@app.get("/health")
def health():
    return {"status": "ok", "documents": assistant.documents}


@app.post("/upload")
async def upload_pdf(file: UploadFile = File(...)):
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Please upload a PDF file.")
    name = os.path.basename(file.filename)  # never trust client-supplied paths
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, name)
        with open(path, "wb") as f:
            f.write(await file.read())
        try:
            chunks = assistant.ingest_pdfs([path], display_names=[name])
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
    return {"message": f"{name} indexed", "chunks": chunks}


@app.post("/query")
def query(q: Question):
    return assistant.ask(q.question, mode=q.mode)


@app.delete("/documents")
def reset():
    assistant.reset()
    return {"message": "Index cleared"}
