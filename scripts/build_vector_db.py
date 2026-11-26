import os
import json
from pathlib import Path
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent.parent / '.env')

from langchain_community.vectorstores import FAISS
from langchain_community.embeddings.fastembed import FastEmbedEmbeddings

BASE_DIR = Path(__file__).resolve().parent.parent
CHUNKS_PATH = BASE_DIR / "data" / "4_structured_chunks" / "chunks.json"
VECTOR_DB_DIR = BASE_DIR / "data" / "5_vector_db"

def build_vector_db():
    if not os.environ.get("OPENAI_API_KEY"):
        print("Error: OPENAI_API_KEY not found in .env file.")
        return

    if not CHUNKS_PATH.exists():
        print(f"Error: {CHUNKS_PATH} not found. Run ingest_books.py first.")
        return

    print("Loading chunks from JSON...")
    with open(CHUNKS_PATH, "r", encoding="utf-8") as f:
        chunks_data = json.load(f)

    if not chunks_data:
        print("Error: No chunks found in JSON.")
        return

    print(f"Loaded {len(chunks_data)} chunks. Extracting text and metadata...")
    texts = []
    metadatas = []
    
    for chunk in chunks_data:
        texts.append(chunk["content"])
        metadatas.append({
            "chunk_id": chunk["chunk_id"],
            "source": chunk["source"]
        })

    print("\nInitializing Local FastEmbed Embeddings (all-MiniLM-L6-v2)...")
    embeddings = FastEmbedEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

    print("Generating embeddings and building FAISS index...")
    vector_store = FAISS.from_texts(texts, embeddings, metadatas=metadatas)

    VECTOR_DB_DIR.mkdir(parents=True, exist_ok=True)
    print(f"\nSaving FAISS index to {VECTOR_DB_DIR}...")
    vector_store.save_local(str(VECTOR_DB_DIR))
    print("Vector database built successfully!")

if __name__ == "__main__":
    build_vector_db()
