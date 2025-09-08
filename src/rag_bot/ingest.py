
from __future__ import annotations
import os, glob, click
from .retriever import Retriever

def load_text_files(source_dir: str):
    patterns = ["*.txt", "*.md"]
    files = []
    for p in patterns:
        files.extend(glob.glob(os.path.join(source_dir, p)))
    texts, sources = [], []
    for f in files:
        try:
            with open(f, "r", encoding="utf-8") as fh:
                texts.append(fh.read())
                sources.append(os.path.basename(f))
        except Exception as e:
            print(f"Skipping {f}: {e}")
    return texts, sources

@click.command()
@click.option("--source", type=click.Path(exists=True, file_okay=False), default="./data", help="Folder with .txt/.md files")
def main(source: str):
    retriever = Retriever.from_settings()
    texts, sources = load_text_files(source)
    if not texts:
        click.echo("No .txt/.md files found to ingest.")
        return
    retriever.ingest_texts(texts, sources)
    click.echo(f"Ingested {len(texts)} documents.")

if __name__ == "__main__":
    main()
