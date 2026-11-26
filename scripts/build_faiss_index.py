import os
import json
import faiss
import numpy as np
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
VECTOR_STORE_DIR = BASE_DIR / "data" / "5_vector_store"
VECTORS_JSON_PATH = VECTOR_STORE_DIR / "vectors.json"
FAISS_INDEX_PATH = VECTOR_STORE_DIR / "index.faiss"

def build_faiss_index():
    print("Initializing FAISS Index Build...")

    if not VECTORS_JSON_PATH.exists():
        print(f"Error: {VECTORS_JSON_PATH} not found. Run generate_embeddings.py first.")
        return

    print("Loading vectors.json into memory...")
    with open(VECTORS_JSON_PATH, "r", encoding="utf-8") as f:
        chunks_data = json.load(f)

    if not chunks_data:
        print("Error: No data found in vectors.json.")
        return

    num_vectors = len(chunks_data)
    dimensions = len(chunks_data[0]["embedding"])
    print(f"Loaded {num_vectors} vectors with exactly {dimensions} dimensions.")

    print(f"Converting vectors to float32 Numpy matrix...")
    vectors_list = [chunk["embedding"] for chunk in chunks_data]
    vector_matrix = np.array(vectors_list).astype("float32")

    faiss.normalize_L2(vector_matrix)

    print("Building exact search index (IndexFlatL2)...")
    index = faiss.IndexFlatL2(dimensions)

    index.add(vector_matrix)
    print(f"FAISS Index populated. Total vectors in index: {index.ntotal}")

    print(f"Saving binary index to {FAISS_INDEX_PATH}...")
    faiss.write_index(index, str(FAISS_INDEX_PATH))

    print("\nFAISS Index built successfully! Your architecture is now ready for Semantic Retrieval.")

if __name__ == "__main__":
    build_faiss_index()
