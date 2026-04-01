from core.processor import process_audio, process_image, process_text, chunk
from core.embedder import embed


def ingest_audio(path):
    text = process_audio(path)
    chunks = chunk(text)
    vectors = embed(chunks)
    return chunks, vectors, "audio"


def ingest_image(path):
    text = process_image(path)

    if not text.strip():
        return [], [], "image"

    chunks = chunk(text)
    vectors = embed(chunks)

    return chunks, vectors, "image"


def ingest_text(text):
    clean = process_text(text)
    chunks = chunk(clean)
    vectors = embed(chunks)
    return chunks, vectors, "text"