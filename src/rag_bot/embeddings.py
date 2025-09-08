
from __future__ import annotations
from sentence_transformers import SentenceTransformer
from typing import List
from .config import SETTINGS

class Embeddings:
    def __init__(self, model_name: str):
        self.model = SentenceTransformer(model_name)

    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        """Generate embeddings for a list of texts using sentence transformers"""
        embeddings = self.model.encode(texts, convert_to_tensor=False)
        return embeddings.tolist() if hasattr(embeddings, 'tolist') else embeddings

    def embed_query(self, query: str) -> List[float]:
        """Generate embedding for a single query using sentence transformers"""
        embedding = self.model.encode([query], convert_to_tensor=False)
        return embedding[0].tolist() if hasattr(embedding[0], 'tolist') else embedding[0]
