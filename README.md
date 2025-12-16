# RAG Pipeline

Minimal Retrieval-Augmented Generation pipeline with in-memory vector store.

## Quick Start

```bash
pip install -r requirements.txt
export OPENAI_API_KEY=your-key
python main.py
```

## Features

- Document chunking with overlap
- OpenAI embeddings (text-embedding-3-small)
- In-memory vector store with cosine similarity
- Context-aware generation with GPT-4o-mini

## Usage

```python
from main import RAGPipeline

rag = RAGPipeline()
rag.ingest("Your document text here...", source="doc.txt")
answer = rag.query("What is this about?")
```

## Extend

- Swap `SimpleVectorStore` for Chroma/Pinecone
- Add PDF/HTML ingestion
- Implement hybrid search (BM25 + vector)
