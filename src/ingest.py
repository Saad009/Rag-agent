print("Script started")
from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
import ollama
import numpy as np
import faiss
import json
import os

DOCS_PATH = "data/"
INDEX_PATH = "faiss_index"

def ingest():
    print("Loading documents...")
    loader = DirectoryLoader(DOCS_PATH, glob="**/*.pdf", loader_cls=PyPDFLoader)
    docs = loader.load()

    if not docs:
        print("No PDFs found.")
        return

    print(f"Loaded {len(docs)} pages. Splitting into chunks...")
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    chunks = splitter.split_documents(docs)
    print(f"Got {len(chunks)} chunks")

    print("Embedding chunks...")
    embeddings = []
    texts = []
    metadatas = []

    for i, chunk in enumerate(chunks):
        try:
            emb = ollama.embeddings(
                model="nomic-embed-text",
                prompt=chunk.page_content
            )["embedding"]
            embeddings.append(emb)
            texts.append(chunk.page_content)
            metadatas.append(chunk.metadata)
            if (i + 1) % 10 == 0:
                print(f"  {i+1}/{len(chunks)} done...")
        except Exception as e:
            print(f"  Error on chunk {i}: {e}")

    print("Saving index...")
    os.makedirs(INDEX_PATH, exist_ok=True)

    arr = np.array(embeddings, dtype="float32")
    index = faiss.IndexFlatL2(arr.shape[1])
    index.add(arr)
    faiss.write_index(index, f"{INDEX_PATH}/index.faiss")

    with open(f"{INDEX_PATH}/texts.json", "w") as f:
        json.dump({"texts": texts, "metadatas": metadatas}, f)

    print(f"Done! {len(texts)} chunks saved to {INDEX_PATH}")

if __name__ == "__main__":
    ingest()