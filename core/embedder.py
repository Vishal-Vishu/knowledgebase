import requests
import numpy as np
from config import OLLAMA_BASE_URL, MODEL_EMBED


def embed(texts):
    vectors = []

    for t in texts:
        res = requests.post(
            f"{OLLAMA_BASE_URL}/api/embeddings",
            json={"model": MODEL_EMBED, "prompt": t}
        )
        vectors.append(res.json()["embedding"])

    return np.array(vectors).astype("float32")