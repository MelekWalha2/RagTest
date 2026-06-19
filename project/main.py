import os
import time

from llama_index.core import (
    VectorStoreIndex,
    SimpleDirectoryReader,
    StorageContext,
    load_index_from_storage,
    Settings,
)
from llama_index.llms.ollama import Ollama
from llama_index.embeddings.huggingface import HuggingFaceEmbedding

PERSIST_DIR = "./storage"


class DebugOllama(Ollama):
    """Intercepts chat calls to print the full prompt the LLM actually receives."""
    def chat(self, messages, **kwargs):
        print("\n========== FULL LLM PROMPT ==========\n")
        for m in messages:
            print(f"[{m.role.upper()}]:\n{m.content}\n")
        print("=" * 60 + "\n")
        return super().chat(messages, **kwargs)


t0 = time.time()
embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-small-en")
Settings.embed_model = embed_model
print(f"Embedding model loaded in {time.time() - t0:.2f}s")

llm = DebugOllama(
    model="llama3",
    request_timeout=180.0,
    base_url="http://127.0.0.1:11434",
)
Settings.llm = llm

if os.path.exists(PERSIST_DIR):
    print("Loading existing index from disk...")
    storage_context = StorageContext.from_defaults(persist_dir=PERSIST_DIR)
    index = load_index_from_storage(storage_context)
else:
    print("Building index from scratch...")
    documents = SimpleDirectoryReader("data", required_exts=[".pdf"]).load_data()

    print("\nSample of extracted text:\n")
    print(documents[0].text[:1000])
    print("\n" + "=" * 50 + "\n")

    index = VectorStoreIndex.from_documents(
        documents,
        embed_model=embed_model,
        show_progress=True,
    )
    index.storage_context.persist(persist_dir=PERSIST_DIR)
    print("Index saved to disk.")

query_engine = index.as_query_engine(
    llm=llm,
    similarity_top_k=3,
    response_mode="compact",
)

query = "What is LoRA?"
response = query_engine.query(query)

print("\n========== FINAL ANSWER ==========\n")
print(response)

# uncomment to inspect which chunks were retrieved
# print("\n========== RETRIEVED CHUNKS ==========\n")
# for i, node in enumerate(response.source_nodes):
#     print(f"[Chunk {i+1}]\n")
#     print(node.text)
#     print("\n" + "-" * 50 + "\n")