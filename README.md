# RAG Agent

A local Retrieval-Augmented Generation (RAG) agent built with Python, FAISS, and Ollama.
Ask questions about your own documents and get AI-powered answers with sources.

## How it works
1. Documents are loaded and split into chunks
2. Each chunk is embedded using `nomic-embed-text` via Ollama
3. Embeddings are stored in a FAISS index
4. At query time, the most relevant chunks are retrieved
5. A local LLM (tinyllama) generates an answer using the retrieved context

## Requirements
- Python 3.11+
- Ollama installed and running
- Models: `tinyllama` and `nomic-embed-text`

## Setup
```bash
git clone https://github.com/YOUR_USERNAME/rag-agent.git
cd rag-agent
python -m venv venv
venv\Scripts\activate.bat
pip install -r requirements.txt
```

## Usage
1. Add PDF files to the `data/` folder
2. Run ingestion:
```bash
cd src
python ingest.py
```
3. Start the agent:
```bash
python agent.py
```

## Pull required Ollama models
```bash
ollama pull tinyllama
ollama pull nomic-embed-text
```
```

Save with `Ctrl + S`. Now in your cmd terminal run:
```
cd ..
git init
git add .
git commit -m "Initial RAG agent with FAISS and Ollama"