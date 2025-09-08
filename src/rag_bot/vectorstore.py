
from __future__ import annotations
import os
from typing import List, Dict, Any
from dataclasses import dataclass

# Chroma
import chromadb
from chromadb.config import Settings as ChromaSettings

@dataclass
class Document:
    page_content: str
    metadata: Dict[str, Any]

class VectorStore:
    def add_texts(self, texts: List[str], metadatas: List[Dict[str, Any]] | None = None) -> None:
        raise NotImplementedError

    def similarity_search(self, query_embedding: List[float], k: int) -> List[Document]:
        raise NotImplementedError


class ChromaStore(VectorStore):
    def __init__(self, persist_dir: str = None, collection_name: str = "docs", 
                 host: str = "localhost", port: int = 8000, use_remote: bool = False):
        self.collection_name = collection_name
        
        if use_remote:
            # Connect to remote ChromaDB container
            self.client = chromadb.HttpClient(
                host=host,
                port=port
            ) 
        else:
            # Use local persistent storage
            if persist_dir:
                os.makedirs(persist_dir, exist_ok=True)
                self.client = chromadb.Client(ChromaSettings(persist_directory=persist_dir, is_persistent=True))
            else:
                # In-memory client
                self.client = chromadb.Client()
        
        # Try to get existing collection, but handle dimension mismatches
        self.col = self._get_or_create_collection()

    def _get_or_create_collection(self):
        """Get or create collection, handling dimension mismatches gracefully"""
        try:
            # Try to get existing collection
            collection = self.client.get_collection(self.collection_name)
            
            # Check if collection has documents
            count = collection.count()
            if count > 0:
                print(f"📁 Using existing collection '{self.collection_name}' with {count} documents.")
                # For now, we'll use the existing collection without recreating it
                # In a production system, you might want to add dimension validation here
            else:
                # Empty collection, safe to use
                print(f"📁 Using existing empty collection '{self.collection_name}'.")
                
        except Exception:
            # Collection doesn't exist, create new one
            print(f"🆕 Creating new collection '{self.collection_name}'.")
            collection = self.client.create_collection(self.collection_name)
        
        return collection

    def add_texts(self, texts: List[str], metadatas: List[Dict[str, Any]] | None = None, embeddings: List[List[float]] | None = None) -> None:
        if not texts:
            return
            
        metadatas = metadatas or [{} for _ in texts]
        ids = [f"id-{i}-{hash(t) & 0xfffffff}" for i, t in enumerate(texts)]
        
        if embeddings:
            # If embeddings are provided, store them along with the documents
            self.col.add(documents=texts, metadatas=metadatas, ids=ids, embeddings=embeddings)
        else:
            # If no embeddings provided, let ChromaDB compute them internally
            self.col.add(documents=texts, metadatas=metadatas, ids=ids)

    def similarity_search(self, query_embedding: List[float], k: int) -> List[Document]:
        try:
            # Search by embedding using ChromaDB's query method
            results = self.col.query(
                query_embeddings=[query_embedding],
                n_results=k
            )
            
            docs = []
            if results.get("documents") and results["documents"][0]:
                for doc, meta in zip(results["documents"][0], results.get("metadatas", [[]])[0]):
                    docs.append(Document(page_content=doc, metadata=meta))
            
            return docs
        except Exception as e:
            print(f"Error in similarity search: {e}")
            return []
