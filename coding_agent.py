from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.core import (
    VectorStoreIndex,
    SimpleDirectoryReader,
    Settings,
    StorageContext,
    load_index_from_storage,
)
import hashlib
import os
import requests
import json
from dotenv import load_dotenv
from pathlib import Path
load_dotenv()


# ----------------------------
# LM Studio API configuration
# ----------------------------
LM_STUDIO_API_URL = os.getenv("LM_STUDIO_API_URL", "http://localhost:1234/v1/chat/completions")
LM_STUDIO_API_KEY = os.getenv("LM_STUDIO_API_KEY", "sk-lm-Hzi4rU2R:bngYSnhtLQT5E6ttxzpW")  # Prefer env var over hardcoding
LM_STUDIO_MODEL = os.getenv("LM_STUDIO_MODEL", "google/gemma-3-4b:2")


# ----------------------------
# Embeddings (NO OpenAI key)
# ----------------------------
# LlamaIndex defaults to OpenAI embeddings unless you set Settings.embed_model.
# Use a local HuggingFace embedding model instead. [1](https://developers.llamaindex.ai/python/framework/module_guides/storing/save_load/)
try:
    from llama_index.embeddings.huggingface import HuggingFaceEmbedding
except ImportError as e:
    raise SystemExit(
        "Missing dependency for local embeddings.\n"
        "Install:\n"
        "  pip install llama-index-embeddings-huggingface\n"
        f"Original error: {e}"
    )

Settings.embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-small-en-v1.5")

# Optional chunking tweaks (uncomment if you want smaller chunks)
Settings.chunk_size = 512
Settings.chunk_overlap = 50

# Retrieval configuration
TOP_K = int(os.getenv("TOP_K", "4"))

# Persistence configuration
# Default persist folder: ./storage (LlamaIndex default is also ./storage). [1](https://developers.llamaindex.ai/python/framework/module_guides/storing/save_load/)
PERSIST_DIR = Path(os.getenv("PERSIST_DIR", "storage"))

# Debugging options
PRINT_RETRIEVED_SNIPPETS = os.getenv("PRINT_RETRIEVED_SNIPPETS", "0") == "1"

def file_fingerprint(path: Path) -> str:
    """Create a simple fingerprint so we can rebuild the index when code_snippets.txt changes."""
    # Use mtime + size for speed (good enough for local dev)
    stat = path.stat()
    raw = f"{path.resolve()}|{stat.st_size}|{stat.st_mtime}".encode("utf-8")
    return hashlib.sha256(raw).hexdigest()

def load_or_build_index(snippets_file: Path, persist_dir: Path) -> VectorStoreIndex:
    """
    Load index from disk if present; otherwise build it from code_snippets.txt and persist it.
    Uses LlamaIndex's persist/load APIs. [1](https://developers.llamaindex.ai/python/framework/module_guides/storing/save_load/)[2](https://llamaindexxx.readthedocs.io/en/latest/module_guides/storing/customization.html)
    Also rebuilds if the snippets file changed (fingerprint mismatch).
    """
    persist_dir.mkdir(parents=True, exist_ok=True)
    meta_path = persist_dir / "snippets_meta.json"

    current_fp = file_fingerprint(snippets_file)
    stored_fp = None

    if meta_path.exists():
        try:
            stored_fp = json.loads(meta_path.read_text(encoding="utf-8")).get("fingerprint")
        except Exception:
            stored_fp = None

    # Check if we have a persisted index + matching fingerprint
    # A simple check: if index store exists and fingerprint matches, load.
    # LlamaIndex persists stores into the persist_dir. [1](https://developers.llamaindex.ai/python/framework/module_guides/storing/save_load/)
    has_persisted_data = any((persist_dir / f).exists() for f in ["docstore.json", "index_store.json", "vector_store.json"])

    if has_persisted_data and stored_fp == current_fp:
        # Load from storage
        storage_context = StorageContext.from_defaults(persist_dir=str(persist_dir))
        index = load_index_from_storage(storage_context)
        return index

    # Otherwise build a fresh index
    documents = SimpleDirectoryReader(input_files=[str(snippets_file)]).load_data()
    index = VectorStoreIndex.from_documents(documents)

    # Persist to disk
    index.storage_context.persist(persist_dir=str(persist_dir))  # [1](https://developers.llamaindex.ai/python/framework/module_guides/storing/save_load/)

    # Save fingerprint metadata
    meta_path.write_text(json.dumps({"fingerprint": current_fp}, indent=2), encoding="utf-8")

    return index

def lm_studio_chat(user_question: str, context: str = "") -> str:
    """
    Calls LM Studio (OpenAI-compatible chat completions endpoint).
    We pass retrieved context as part of the prompt.
    """
    headers = {
        "Content-Type": "application/json",
    }
    if LM_STUDIO_API_KEY:
        headers["Authorization"] = f"Bearer {LM_STUDIO_API_KEY}"

    # Simple RAG prompt template
    prompt = (
        "You are a coding assistant. Use the provided context to answer the question.\n\n"
        f"Context:\n{context}\n\n"
        f"Question:\n{user_question}\n\n"
        "Answer (be concise, include code when helpful):"
    )

    data = {
        "model": LM_STUDIO_MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.2,
    }

    try:
        response = requests.post(LM_STUDIO_API_URL, headers=headers, data=json.dumps(data), timeout=120)
        response.raise_for_status()
        json_response = response.json()
        return json_response["choices"][0]["message"]["content"]
    except requests.exceptions.RequestException as e:
        return f"Error during API request: {e}"





def main():
    script_dir = Path(__file__).resolve().parent
    snippets_path = Path(os.getenv("SNIPPETS_FILE", script_dir / "code_snippets.txt"))

    if not snippets_path.exists():
        raise SystemExit(f"Missing snippets file: {snippets_path}")

    # Load or build persisted index
    try:
        index = load_or_build_index(snippets_path, PERSIST_DIR)
    except Exception as e:
        raise SystemExit(f"Failed to load/build index: {e}")

    # Use retriever only (avoids Settings.llm default OpenAI)
    retriever = index.as_retriever(similarity_top_k=TOP_K)

    print("✅ Coding agent ready (with persistent index).")
    print(f"• Snippets file: {snippets_path}")
    print(f"• Persist dir  : {PERSIST_DIR.resolve()}")
    print(f"• Top-K        : {TOP_K}")
    print("Type 'exit' to quit.\n")

    while True:
        user_input = input("Ask me about the code snippets: ").strip()
        if user_input.lower() in {"exit", "quit"}:
            break
        if not user_input:
            continue

        nodes = retriever.retrieve(user_input)
        context = "\n\n---\n\n".join(n.get_content() for n in nodes)

        if PRINT_RETRIEVED_SNIPPETS:
            print("\n[DEBUG] Retrieved snippets:")
            for i, node in enumerate(nodes, start=1):
                score_str = f"{node.score:.4f}" if getattr(node, "score", None) is not None else "N/A"
                print(f"\n--- Snippet {i} (score={score_str}) ---")
                print(node.get_content())
            print("\n[END DEBUG]\n")

        answer = lm_studio_chat(user_input, context)
        print("\n" + answer + "\n")


if __name__ == "__main__":
    main()
