import os
import json
import time
import requests
from pathlib import Path
from dotenv import load_dotenv
from tqdm import tqdm

BASE_DIR = Path(__file__).resolve().parent.parent
ENV_PATH = BASE_DIR / '.env'
CHUNKS_PATH = BASE_DIR / "data" / "4_structured_chunks" / "chunks.json"
VECTOR_STORE_DIR = BASE_DIR / "data" / "5_vector_store"
VECTOR_STORE_PATH = VECTOR_STORE_DIR / "vectors.json"

load_dotenv(ENV_PATH)

EMBEDDING_MODEL = "gemini-embedding-001"

def generate_embeddings():
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        print("Error: GEMINI_API_KEY not found in .env file.")
        return

    if not CHUNKS_PATH.exists():
        print(f"Error: {CHUNKS_PATH} not found.")
        return

    print("Loading chunks from JSON...")
    with open(CHUNKS_PATH, "r", encoding="utf-8") as f:
        chunks_data = json.load(f)

    if not chunks_data:
        print("Error: No chunks found in JSON.")
        return

    total_chunks = len(chunks_data)
    print(f"Loaded {total_chunks} chunks.")
    
    VECTOR_STORE_DIR.mkdir(parents=True, exist_ok=True)
    
    processed_chunks = []
    processed_ids = set()
    
    if VECTOR_STORE_PATH.exists():
        with open(VECTOR_STORE_PATH, "r", encoding="utf-8") as f:
            try:
                processed_chunks = json.load(f)
                processed_ids = {item["chunk_id"] for item in processed_chunks}
                print(f"Found existing vectors.json with {len(processed_chunks)} items. Resuming...")
            except json.JSONDecodeError:
                print("Existing vectors.json is corrupted. Starting fresh.")

    url = f"https://generativelanguage.googleapis.com/v1beta/models/{EMBEDDING_MODEL}:batchEmbedContents?key={api_key}"
    
    BATCH_SIZE = 20
    
    chunks_to_process = [c for c in chunks_data if c["chunk_id"] not in processed_ids]
    
    if not chunks_to_process:
        print("All chunks have already been embedded! Pipeline complete.")
        return
        
    print(f"Need to process {len(chunks_to_process)} chunks.")
    print(f"\nConnecting to Google Gemini API ({EMBEDDING_MODEL}) via REST...")
    
    try:
        for i in tqdm(range(0, len(chunks_to_process), BATCH_SIZE), desc="Generating Embeddings"):
            batch = chunks_to_process[i:i + BATCH_SIZE]
            
            requests_list = []
            for chunk in batch:
                requests_list.append({
                    "model": f"models/{EMBEDDING_MODEL}",
                    "content": {
                        "parts": [{"text": chunk["content"]}]
                    }
                })
                
            payload = {"requests": requests_list}
            headers = {"Content-Type": "application/json"}
            
            try:
                max_retries = 3
                for attempt in range(max_retries):
                    response = requests.post(url, json=payload, headers=headers, timeout=30)
                    
                    if response.status_code == 429:
                        wait_time = 30 * (attempt + 1)  # 30s, 60s, 90s
                        print(f"\nRate limited. Waiting {wait_time}s before retry {attempt+1}/{max_retries}...")
                        time.sleep(wait_time)
                        continue
                    break
                
                if response.status_code != 200:
                    print(f"\nAPI Error: {response.status_code}")
                    print(response.text[:500])
                    print("Progress has been saved. Please retry later.")
                    break
                    
                result_json = response.json()
                embeddings_data = result_json.get("embeddings", [])
                
                if len(embeddings_data) != len(batch):
                    print(f"\nMismatch: Sent {len(batch)} but received {len(embeddings_data)}")
                    break
                    
                for j, chunk in enumerate(batch):
                    processed_chunks.append({
                        "chunk_id": chunk["chunk_id"],
                        "source": chunk["source"],
                        "raw_text": chunk["content"],
                        "embedding": embeddings_data[j]["values"]
                    })
                
                with open(VECTOR_STORE_PATH, "w", encoding="utf-8") as f:
                    json.dump(processed_chunks, f, ensure_ascii=False)
                    
                time.sleep(4.0)
                
            except Exception as e:
                print(f"\nNetwork Error during batch starting at index {i}: {e}")
                print("Progress has been saved. You can rerun the script to resume from this batch.")
                break
                
    except KeyboardInterrupt:
        print("\nProcess interrupted by user. Progress has been saved.")
        
    print(f"\nDone! Saved {len(processed_chunks)} total vectors to {VECTOR_STORE_PATH}")
    
    if len(processed_chunks) > 0:
        dims = len(processed_chunks[0]["embedding"])
        print(f"Verified Semantic Vector Dimensions: {dims}")

if __name__ == "__main__":
    generate_embeddings()
