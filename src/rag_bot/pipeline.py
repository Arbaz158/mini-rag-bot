from __future__ import annotations
from typing import List
from .retriever import Retriever, Document
from .llm import get_llm
from .config import SETTINGS

SYSTEM_PROMPT = (
    "You are a RAG assistant that ONLY answers questions based on the provided context.\n"
    "IMPORTANT: You must ONLY use information from the provided context to answer questions.\n"
    "If the context does not contain enough information to answer the question, respond with: 'I cannot answer this question based on the available context.'\n"
    "Do not use any external knowledge or pre-trained information.\n\n"
    "Context:\n{context}\n\n"
    "Question:\n{question}\n\n"
    "Answer:"
)

class RAGPipeline:
    def __init__(self, retriever: Retriever):
        self.retriever = retriever
        self.llm = get_llm()

    def format_context(self, docs: List[Document]) -> str:
        if not docs:
            return "No relevant documents found in the knowledge base."
        return "\n---\n".join(
            [f"[source: {d.metadata.get('source','unknown')}]\n{d.page_content}" for d in docs]
        )

    def answer(self, question: str) -> dict:
        docs = self.retriever.query(question, k=SETTINGS.top_k)
        context = self.format_context(docs)
        prompt = SYSTEM_PROMPT.format(context=context, question=question)
        result = self.llm.generate(prompt)
        return {"answer": result, "contexts": docs}
