import requests
from config import OLLAMA_BASE_URL, MODEL_CHAT


def generate_response(prompt: str) -> str:
    res = requests.post(
        f"{OLLAMA_BASE_URL}/api/generate",
        json={
            "model": MODEL_CHAT,
            "prompt": prompt,
            "stream": False
        }
    )

    return res.json()["response"]