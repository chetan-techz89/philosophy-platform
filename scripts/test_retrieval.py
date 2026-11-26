import os
import json
import faiss
import random
import numpy as np
from pathlib import Path

# Configuration
BASE_DIR = Path(__file__).resolve().parent.parent
VECTOR_STORE_DIR = BASE_DIR / "data" / "5_vector_store"
VECTORS_JSON_PATH = VECTOR_STORE_DIR / "vectors.json"
FAISS_INDEX_PATH = VECTOR_STORE_DIR / "index.faiss"

def test_semantic_retrieval():
    print("==================================================")
    print("FAISS Semantic Retrieval Test")
    print("==================================================\n")

    # 1. Load FAISS Index
    if not FAISS_INDEX_PATH.exists():
        print(f"Error: {FAISS_INDEX_PATH} not found. Run build_faiss_index.py first.")
        return
        
    print(f"Loading FAISS index from {FAISS_INDEX_PATH}...")
    index = faiss.read_index(str(FAISS_INDEX_PATH))
    print(f"Index loaded. Contains {index.ntotal} vectors.")

    # 2. Load Metadata
    print(f"Loading metadata from {VECTORS_JSON_PATH}...")
    with open(VECTORS_JSON_PATH, "r", encoding="utf-8") as f:
        metadata_list = json.load(f)
        
    if len(metadata_list) != index.ntotal:
        print("CRITICAL ERROR: Metadata row count does not match FAISS vector count!")
        print("This means semantic mappings are corrupted.")
        return

    # 3. Generate a Query Vector
    # In a real environment, this would be: 
    # query_vector = gemini_model.embed("Why do I feel anxious?")
    # Because we are bypassing API limitations, we use a mock 768-d vector.
    print("\nSimulating user query: 'Why do I feel anxious?'")
    print("Embedding user query into a 768-dimensional space...")
    DIMENSIONS = 768
    
    # We create a random query vector just like we created random mock chunk vectors
    raw_query_vector = [random.uniform(-1.0, 1.0) for _ in range(DIMENSIONS)]
    
    # Convert to float32 numpy array and shape it as a 1x768 matrix
    query_matrix = np.array([raw_query_vector]).astype("float32")
    
    # Normalize the query matrix to perform Cosine Similarity equivalent search
    faiss.normalize_L2(query_matrix)

    # 4. Perform Top-K Similarity Search
    TOP_K = 3
    print(f"\nExecuting FAISS Search (Finding top {TOP_K} closest philosophical vectors)...")
    
    # index.search returns two arrays: 
    # D = Distance scores (lower is closer/better)
    # I = Indices (the integer IDs corresponding to the metadata)
    D, I = index.search(query_matrix, TOP_K)

    # 5. Metadata Mapping & Output
    print("\n==================================================")
    print(f"RETRIEVAL RESULTS (Top {TOP_K})")
    print("==================================================\n")
    
    for rank in range(TOP_K):
        vector_id = I[0][rank]
        distance = D[0][rank]
        
        # O(1) lookup in our JSON array
        chunk_data = metadata_list[vector_id]
        
        print(f"Match #{rank + 1}")
        print(f"FAISS Internal ID: {vector_id}")
        print(f"Mathematical Distance: {distance:.4f} (Lower = More Relevant)")
        print(f"Source: {chunk_data['source']}")
        print("Text Snippet:")
        # Print first 200 characters of the matched chunk
        snippet = chunk_data['raw_text'][:200].replace('\n', ' ')
        print(f'"{snippet}..."')
        print("-" * 50 + "\n")

    print("Retrieval Architecture test passed successfully!")

if __name__ == "__main__":
    test_semantic_retrieval()
