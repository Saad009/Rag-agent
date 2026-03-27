import sys
import os
import traceback
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import ollama
import numpy as np
import faiss
import json


INDEX_PATH = "../faiss_index"

def search(query, k=3):
    index = faiss.read_index(f"{INDEX_PATH}/index.faiss")
    with open(f"{INDEX_PATH}/texts.json", "r") as f:
        data = json.load(f)
    emb = ollama.embeddings(model="nomic-embed-text", prompt=query)["embedding"]
    arr = np.array([emb], dtype="float32")
    _, indices = index.search(arr, k)
    results = []
    for i in indices[0]:
        if i != -1:
            results.append({
                "text": data["texts"][i],
                "source": data["metadatas"][i].get("source", "unknown")
            })
    return results

def generate(prompt):
    response = ollama.chat(
        model="tinyllama",
        messages=[{"role": "user", "content": prompt}],
        options={"num_ctx": 2048, "temperature": 0.7}
    )
    return response["message"]["content"]

def ask(question):
    print("Searching documents...")
    docs = search(question, k=2)  # reduced from 3 to 2
    print(f"Found {len(docs)} relevant chunks")

    # Trim each chunk to avoid overloading the model
    context = "\n\n".join([d["text"][:300] for d in docs])
    sources = list(set([d["source"] for d in docs]))

    prompt = f"""Answer briefly using only the context below.

Context:
{context}

Question: {question}
Answer:"""

    print("Generating answer...")
    answer = generate(prompt)
    return f"{answer}\n\n--- Sources ---\n" + "\n".join(sources)
    
if __name__ == "__main__":
    print("RAG Agent ready! Type 'quit' to exit.\n")
    while True:
        try:
            question = input("You: ").strip()
            if not question:
                continue
            if question.lower() == "quit":
                print("Bye!")
                break
            print(f"\nAgent: {ask(question)}\n")
        except KeyboardInterrupt:
            print("\nBye!")
            break
        except Exception as e:
            traceback.print_exc()