
from __future__ import annotations
from typing import List, Dict, Any
from .embeddings import Embeddings
from .vectorstore import VectorStore, ChromaStore, Document
from .config import SETTINGS
import os

class Retriever:
    def __init__(self, embeddings: Embeddings, store: VectorStore):
        self.embeddings = embeddings
        self.store = store

    @classmethod
    def from_settings(cls, settings=SETTINGS) -> "Retriever":
        emb = Embeddings(settings.embed_model)
        
        if settings.use_remote_chroma:
            # Use remote ChromaDB container
            store = ChromaStore(
                collection_name="docs",
                host=settings.chroma_host,
                port=settings.chroma_port,
                use_remote=True
            )
        else:
            # Use local ChromaDB storage
            store = ChromaStore(settings.chroma_dir)
        
        return cls(emb, store)

    def ingest_texts(self, texts: List[str], sources: List[str] | None = None) -> None:
        if not texts:
            return
            
        metadatas = [{"source": s} for s in (sources or ["unknown"] * len(texts))]
        # Generate embeddings for the texts and store them
        embeddings = self.embeddings.embed_texts(texts)
        self.store.add_texts(texts, metadatas, embeddings)

    def query(self, question: str, k: int | None = None) -> List[Document]:
        k = k or SETTINGS.top_k
        # Generate embedding for the query and use similarity search
        query_embedding = self.embeddings.embed_query(question)
        return self.store.similarity_search(query_embedding, k)
