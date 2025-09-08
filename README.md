
# Mini RAG Q&A Bot (Sentence Transformers + OpenAI)

A compact, production-style Retrieval-Augmented Generation (RAG) bot in Python using Sentence Transformers for embeddings and OpenAI GPT models for generation.

## Features
- **Embeddings**: Sentence Transformers (default: `all-MiniLM-L6-v2`)
- **Vector DB**: **Chroma** for persistent vector storage (local or remote container)
- **LLM**: OpenAI GPT models (default: `gpt-4o-mini`)
- **CLI tools**: `ingest` to index files, `ask` to query
- **Flexible Storage**: Support for both local ChromaDB and remote containerized ChromaDB

## Quickstart
```bash
# 1) Setup
python -m venv .venv && source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -U pip
pip install -r requirements.txt


# 3) Set OpenAI API key (required for LLM only)
export OPENAI_API_KEY=sk-...  # Windows PowerShell: $Env:OPENAI_API_KEY="sk-..."

# 4) Ingest sample docs (put your .txt/.md into ./data)
echo "RAG combines retrieval with generation." > data/sample.txt
python -m rag_bot.ingest --source ./data

# 5) Ask a question
python -m rag_bot.cli --question "What is RAG?"
```

## ChromaDB Configuration

### Option 1: Local ChromaDB (Default)
Uses local SQLite storage in `./storage/chroma`:
```bash
# No additional setup needed - works out of the box
```

### Option 2: Remote ChromaDB Container
Use your running ChromaDB container:
```bash
# Start ChromaDB container
docker run -d --rm --name chromadb -p 8000:8000 -v ./chroma:/chroma/chroma -e IS_PERSISTENT=TRUE -e ANONYMIZED_TELEMETRY=TRUE chromadb/chroma:0.6.3

# Set environment variables
export RAG_USE_REMOTE_CHROMA=true
export RAG_CHROMA_HOST=localhost
export RAG_CHROMA_PORT=8000

# Windows PowerShell:
$Env:RAG_USE_REMOTE_CHROMA="true"
$Env:RAG_CHROMA_HOST="localhost"
$Env:RAG_CHROMA_PORT="8000"
```

## Configuration
Configure via env vars or defaults:
- `RAG_EMBED_MODEL` (default: `all-MiniLM-L6-v2`)
- `RAG_CHROMA_DIR` persistent dir for local ChromaDB (default: `./storage/chroma`)
- `RAG_USE_REMOTE_CHROMA` use remote ChromaDB container (default: `false`)
- `RAG_CHROMA_HOST` remote ChromaDB host (default: `localhost`)
- `RAG_CHROMA_PORT` remote ChromaDB port (default: `8000`)
- `RAG_TOP_K` retrieval count (default: `4`)
- `RAG_OPENAI_MODEL` (default: `gpt-4o-mini`)
- `OPENAI_API_KEY` (required for LLM only)

## Benefits of Sentence Transformers

- **Cost-effective**: No API costs for embeddings, only for LLM generation
- **Privacy**: All text processing happens locally, no data sent to external services
- **Performance**: Fast local processing with no network latency
- **Offline capability**: Works without internet connection for embedding generation
- **Customizable**: Can be fine-tuned on domain-specific data if needed

## Notes
- Text loaders support `.txt` and `.md`. Add loaders as needed.
- Local ChromaDB runs fully local with persistence on disk.
- Remote ChromaDB connects via HTTP API to your container.
- Improved system prompt provides more helpful responses even when exact answers aren't in context.
- OpenAI API key is only required for the LLM (GPT-4o-mini), not for embeddings.
