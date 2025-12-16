#!/usr/bin/env python3
"""RAG Pipeline - Simple Retrieval-Augmented Generation with local vector store."""
import json
import os
import hashlib
from dataclasses import dataclass
from openai import OpenAI

@dataclass
class Chunk:
    id: str
    text: str
    embedding: list[float] = None
    metadata: dict = None

class SimpleVectorStore:
    """In-memory vector store with cosine similarity."""
    def __init__(self):
        self.chunks: list[Chunk] = []

    def add(self, chunk: Chunk):
        self.chunks.append(chunk)

    def cosine_similarity(self, a: list[float], b: list[float]) -> float:
        dot = sum(x * y for x, y in zip(a, b))
        norm_a = sum(x * x for x in a) ** 0.5
        norm_b = sum(x * x for x in b) ** 0.5
        return dot / (norm_a * norm_b) if norm_a and norm_b else 0

    def search(self, query_embedding: list[float], top_k: int = 3) -> list[tuple[Chunk, float]]:
        scores = [(c, self.cosine_similarity(query_embedding, c.embedding)) for c in self.chunks]
        return sorted(scores, key=lambda x: x[1], reverse=True)[:top_k]

    def save(self, path: str):
        data = [{"id": c.id, "text": c.text, "embedding": c.embedding, "metadata": c.metadata} for c in self.chunks]
        with open(path, "w") as f:
            json.dump(data, f)

    def load(self, path: str):
        with open(path) as f:
            data = json.load(f)
        self.chunks = [Chunk(**d) for d in data]

class RAGPipeline:
    def __init__(self, model: str = "gpt-4o-mini", embedding_model: str = "text-embedding-3-small"):
        self.client = OpenAI()
        self.model = model
        self.embedding_model = embedding_model
        self.store = SimpleVectorStore()

    def chunk_text(self, text: str, chunk_size: int = 500, overlap: int = 50) -> list[str]:
        """Split text into overlapping chunks."""
        chunks = []
        start = 0
        while start < len(text):
            end = start + chunk_size
            chunks.append(text[start:end])
            start = end - overlap
        return chunks

    def embed(self, text: str) -> list[float]:
        response = self.client.embeddings.create(input=text, model=self.embedding_model)
        return response.data[0].embedding

    def ingest(self, text: str, source: str = "unknown"):
        """Ingest document into vector store."""
        chunks = self.chunk_text(text)
        print(f"Ingesting {len(chunks)} chunks from {source}...")
        for i, chunk_text in enumerate(chunks):
            chunk_id = hashlib.md5(f"{source}:{i}".encode()).hexdigest()[:8]
            embedding = self.embed(chunk_text)
            chunk = Chunk(id=chunk_id, text=chunk_text, embedding=embedding, metadata={"source": source, "index": i})
            self.store.add(chunk)
        print(f"Ingested {len(chunks)} chunks")

    def retrieve(self, query: str, top_k: int = 3) -> list[Chunk]:
        query_embedding = self.embed(query)
        results = self.store.search(query_embedding, top_k)
        return [chunk for chunk, score in results]

    def generate(self, query: str, context_chunks: list[Chunk]) -> str:
        context = "\n\n---\n\n".join([c.text for c in context_chunks])
        messages = [
            {"role": "system", "content": "Answer based on the provided context. If unsure, say so."},
            {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {query}"}
        ]
        response = self.client.chat.completions.create(model=self.model, messages=messages, temperature=0.7)
        return response.choices[0].message.content

    def query(self, question: str, top_k: int = 3) -> str:
        """Full RAG: retrieve relevant chunks and generate answer."""
        chunks = self.retrieve(question, top_k)
        print(f"Retrieved {len(chunks)} relevant chunks")
        return self.generate(question, chunks)

def main():
    rag = RAGPipeline()

    # Sample document
    sample_doc = """
    Retrieval-Augmented Generation (RAG) is a technique that combines retrieval and generation.
    It first retrieves relevant documents from a knowledge base, then uses them as context for generation.
    RAG helps reduce hallucinations by grounding responses in actual data.
    The pipeline typically consists of: document chunking, embedding generation, vector storage,
    similarity search, and finally LLM generation with retrieved context.
    Popular vector databases include Pinecone, Weaviate, Chroma, and FAISS.
    Embedding models like OpenAI's text-embedding-3-small convert text to dense vectors.
    """

    # Ingest and query
    rag.ingest(sample_doc, source="rag_intro.txt")

    question = "What is RAG and how does it help?"
    print(f"\nQuestion: {question}")
    answer = rag.query(question)
    print(f"\nAnswer: {answer}")

if __name__ == "__main__":
    main()
