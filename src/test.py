import ollama
import numpy as np
import faiss
import json

print("Step 1: Loading faiss index...")
index = faiss.read_index("../faiss_index/index.faiss")
print(f"Index loaded, total vectors: {index.ntotal}")

print("Step 2: Loading texts...")
with open("../faiss_index/texts.json", "r") as f:
    data = json.load(f)
print(f"Texts loaded: {len(data['texts'])}")

print("Step 3: Creating query embedding...")
emb = ollama.embeddings(
    model="nomic-embed-text",
    prompt="brain computer interface"
)["embedding"]
print(f"Embedding created, length: {len(emb)}")

print("Step 4: Searching...")
arr = np.array([emb], dtype="float32")
print(f"Array shape: {arr.shape}")
distances, indices = index.search(arr, 3)
print(f"Search done! Indices: {indices}")
print(f"First result: {data['texts'][indices[0][0]][:200]}")
