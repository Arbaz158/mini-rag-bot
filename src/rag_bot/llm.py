
from __future__ import annotations
from typing import List
from .config import SETTINGS

class LLM:
    def generate(self, prompt: str) -> str:
        raise NotImplementedError

class OpenAILLM(LLM):
    def __init__(self):
        from openai import OpenAI
        if not SETTINGS.openai_api_key:
            raise ValueError("OPENAI_API_KEY not set")
        self.client = OpenAI(api_key=SETTINGS.openai_api_key)

    def generate(self, prompt: str) -> str:
        resp = self.client.chat.completions.create(
            model=SETTINGS.openai_model,
            messages=[{"role":"system","content":"You are a helpful assistant."},
                      {"role":"user","content":prompt}],
            temperature=0.2,
            max_tokens=512
        )
        return resp.choices[0].message.content.strip()

def get_llm():
    return OpenAILLM()
