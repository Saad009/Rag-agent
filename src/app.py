import streamlit as st
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

import ollama
import numpy as np
import faiss
import json

INDEX_PATH = "faiss_index"
MODEL_NAME = "tinyllama"
EMBED_MODEL = "nomic-embed-text"

st.set_page_config(
    page_title="RAG Agent",
    page_icon="🧠",
    layout="centered"
)

st.title("🧠 RAG Agent")
st.caption("Ask questions about your lecture notes")

@st.cache_resource
def load_index():
    index = faiss.read_index(f"{INDEX_PATH}/index.faiss")
    with open(f"{INDEX_PATH}/texts.json", "r") as f:
        data = json.load(f)
    return index, data

def search(query, k=2):
    index, data = load_index()
    emb = ollama.embeddings(model=EMBED_MODEL, prompt=query)["embedding"]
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
        model=MODEL_NAME,
        messages=[{"role": "user", "content": prompt}],
        options={"num_ctx": 1024, "temperature": 0.7, "num_predict": 256}
    )
    return response["message"]["content"]

def ask(question):
    docs = search(question)
    context = "\n\n".join([d["text"][:300] for d in docs])
    sources = list(set([d["source"] for d in docs]))

    prompt = f"""Answer briefly using only the context below.

Context:
{context}

Question: {question}
Answer:"""

    answer = generate(prompt)
    return answer, sources

# Chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])
        if "sources" in msg:
            with st.expander("Sources"):
                for s in msg["sources"]:
                    st.caption(s)

# Input box
if question := st.chat_input("Ask something about your documents..."):
    # Show user message
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.write(question)

    # Generate answer
    with st.chat_message("assistant"):
        with st.spinner("Searching and generating..."):
            try:
                answer, sources = ask(question)
                st.write(answer)
                with st.expander("Sources"):
                    for s in sources:
                        st.caption(s)
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "sources": sources
                })
            except Exception as e:
                st.error(f"Error: {str(e)}")
