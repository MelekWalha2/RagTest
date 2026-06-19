# RAG from scratch (learning project)

I built this to actually understand how Retrieval-Augmented Generation works, not just read about it. The idea is simple: instead of asking an LLM a question cold, you first retrieve relevant chunks from your own documents and inject them into the prompt. The LLM then answers using that context.

Everything runs locally — no API keys, no cloud.

## What it does

1. Loads a PDF and splits it into chunks
2. Embeds each chunk using a local HuggingFace model (`BAAI/bge-small-en`)
3. Stores the vectors on disk so you don't have to re-embed every time
4. At query time, retrieves the top-k most similar chunks and passes them to a local LLM (llama3 via Ollama)

The `DebugOllama` class intercepts the LLM call and prints the full prompt before sending it — useful for seeing exactly what context gets retrieved and how it's formatted.

## Stack

- [LlamaIndex](https://github.com/run-llama/llama_index) — indexing and query pipeline
- [BAAI/bge-small-en](https://huggingface.co/BAAI/bge-small-en) — local embedding model
- [Ollama](https://ollama.com/) — runs llama3 locally

## Setup

**Prerequisites:** Python 3.10+, Ollama installed and running

```bash
ollama pull llama3
```

```bash
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # Mac/Linux

pip install -r requirements.txt
```

Add a PDF to `project/data/`, then:

```bash
cd project
python main.py
```

The first run builds the index and saves it to `project/storage/`. After that it loads from disk.

## What I learned

- How chunking and embedding turn a document into something searchable
- The difference between semantic search (retrieval) and generation — they're separate steps that RAG glues together
- Why the quality of retrieved chunks matters more than the LLM itself for factual questions
- How LlamaIndex abstracts the pipeline, and what's actually happening underneath (the debug class makes this visible)
