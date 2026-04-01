from fastapi import FastAPI, UploadFile, File
from pydantic import BaseModel
import shutil
import os

from core.ingest import ingest_audio, ingest_image, ingest_text
from core.vectordb import VectorDB
from core.embedder import embed
from core.llm import generate_response

app = FastAPI()
db = VectorDB()

os.makedirs("data/raw", exist_ok=True)


class Query(BaseModel):
    query: str


class TextInput(BaseModel):
    text: str


@app.post("/upload/audio")
async def upload_audio(file: UploadFile = File(...)):
    path = f"data/raw/{file.filename}"

    with open(path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    chunks, vectors, source = ingest_audio(path)
    db.add(vectors, chunks, [{"source": source}] * len(chunks))

    return {"message": "audio stored", "chunks": len(chunks)}


@app.post("/upload/image")
async def upload_image(file: UploadFile = File(...)):
    path = f"data/raw/{file.filename}"

    with open(path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    chunks, vectors, source = ingest_image(path)
    db.add(vectors, chunks, [{"source": source}] * len(chunks))

    return {"message": "image stored", "chunks": len(chunks)}


@app.post("/upload/text")
async def upload_text(inp: TextInput):
    chunks, vectors, source = ingest_text(inp.text)
    db.add(vectors, chunks, [{"source": source}] * len(chunks))

    return {"message": "text stored", "chunks": len(chunks)}


@app.post("/ask")
async def ask(q: Query):
    q_vec = embed([q.query])
    results = db.search(q_vec)

    context = "\n".join([r["text"] for r in results])

    prompt = f"""
    Use the context below to answer:

    {context}

    Question: {q.query}
    """

    answer = generate_response(prompt)

    return {"answer": answer, "sources": results}