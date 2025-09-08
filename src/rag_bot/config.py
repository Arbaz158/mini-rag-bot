from __future__ import annotations
import os
from typing import Optional
from pydantic import BaseModel, Field
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

class Settings(BaseModel):
    # Sentence transformer embedding model
    embed_model: str = Field(default=os.getenv("RAG_EMBED_MODEL", "all-MiniLM-L6-v2"))
    
    # ChromaDB settings - support both local and remote
    chroma_dir: str = Field(default=os.getenv("RAG_CHROMA_DIR", "./storage/chroma"))
    chroma_host: str = Field(default=os.getenv("RAG_CHROMA_HOST", "localhost"))
    chroma_port: int = Field(default=int(os.getenv("RAG_CHROMA_PORT", "8000")))
    use_remote_chroma: bool = Field(default=os.getenv("RAG_USE_REMOTE_CHROMA", "false").lower() == "true")
    
    top_k: int = Field(default=int(os.getenv("RAG_TOP_K", "4")))
    
    # LLM provider settings (force OpenAI)
    llm_provider: str = Field(default=os.getenv("RAG_LLM_PROVIDER", "openai"))
    
    # OpenAI-specific settings
    openai_model: str = Field(default=os.getenv("RAG_OPENAI_MODEL", "gpt-4o-mini"))
    openai_api_key: Optional[str] = Field(default=os.getenv("OPENAI_API_KEY"))

SETTINGS = Settings()
