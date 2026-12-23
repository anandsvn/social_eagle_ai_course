from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from pydantic import BaseModel
from rag_pipeline import build_vector_store_from_bytes, ask_question

app = FastAPI(title="Basic RAG Backend")

state = {"vector_store": None, "filename": None, "num_chunks": 0}


class QuestionRequest(BaseModel):
    question: str
    k: int = 4
    temperature: float = 0.0


@app.get("/health")
def health_check():
    return {
        "status": "ok",
        "loaded_file": state["filename"],
        "num_chunks": state["num_chunks"],
    }


@app.post("/upload")
async def upload_pdf(
    file: UploadFile = File(...),
    chunk_size: int = Form(1000),
    chunk_overlap: int = Form(200),
):
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")
    if chunk_overlap >= chunk_size:
        raise HTTPException(
            status_code=400,
            detail="chunk_overlap must be smaller than chunk_size.",
        )

    file_bytes = await file.read()
    vector_store, num_chunks = build_vector_store_from_bytes(
        file_bytes, chunk_size=chunk_size, chunk_overlap=chunk_overlap
    )
    state["vector_store"] = vector_store
    state["filename"] = file.filename
    state["num_chunks"] = num_chunks

    return {
        "message": f"Processed {file.filename}",
        "filename": file.filename,
        "num_chunks": num_chunks,
        "chunk_size": chunk_size,
        "chunk_overlap": chunk_overlap,
    }


@app.post("/ask")
def ask(payload: QuestionRequest):
    if state["vector_store"] is None:
        raise HTTPException(status_code=400, detail="Upload a PDF first.")

    answer, sources = ask_question(
        state["vector_store"],
        payload.question,
        k=payload.k,
        temperature=payload.temperature,
    )
    return {"answer": answer, "sources": sources}
