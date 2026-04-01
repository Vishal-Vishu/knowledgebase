import faiss
import numpy as np


class VectorDB:
    def __init__(self):
        self.index = None
        self.data = []

    def add(self, vectors, texts, metadata):
        if len(vectors) == 0:
            print("⚠️ No vectors to add. Skipping...")
            return

        if self.index is None:
            dim = len(vectors[0])
            self.index = faiss.IndexFlatL2(dim)

        self.index.add(vectors)
        self.data.extend(zip(texts, metadata))

    def search(self, query_vector, k=3):
        if self.index is None:
            raise ValueError("No data in DB")

        D, I = self.index.search(query_vector, k)

        results = []
        for i in I[0]:
            text, meta = self.data[i]
            results.append({"text": text, "meta": meta})

        return results