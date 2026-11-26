import os
import sys
from pathlib import Path

# Add the project root to the Python path so we can import Django services
BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(BASE_DIR))

# Load .env variables
from dotenv import load_dotenv
load_dotenv(BASE_DIR / '.env')

from reflections.services.rag_service import process_user_input

def run_test():
    print("==================================================")
    print("TESTING FULL RAG ORCHESTRATION PIPELINE")
    print("==================================================\n")
    
    test_input = "I feel like I'm constantly chasing success but I'm never satisfied. It's exhausting."
    print(f"User Input:\n{test_input}\n")
    
    print("Sending to RAG Orchestrator (This will attempt Gemini Embeddings -> FAISS -> BM25 Fallback -> SambaNova LLM)...")
    print("Waiting for philosophical reflection...\n")
    
    try:
        response = process_user_input(test_input)
        print("==================================================")
        print("FINAL GROUNDED AI GENERATION:")
        print("==================================================\n")
        print(response)
        print("\n==================================================")
    except Exception as e:
        print(f"PIPELINE CRASHED: {e}")

if __name__ == "__main__":
    run_test()
