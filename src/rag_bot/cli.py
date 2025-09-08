
from __future__ import annotations
import click
from .retriever import Retriever
from .pipeline import RAGPipeline

@click.command()
@click.option("--question", prompt=True, help="Your question to the RAG bot.")
def main(question: str):
    retriever = Retriever.from_settings()
    pipeline = RAGPipeline(retriever)
    result = pipeline.answer(question)
    click.echo("\n=== Answer ===\n" + result["answer"] + "\n")
    click.echo("=== Sources ===")
    for i, doc in enumerate(result["contexts"], 1):
        src = doc.metadata.get("source", "unknown")
        click.echo(f"{i}. {src}")

if __name__ == "__main__":
    main()
