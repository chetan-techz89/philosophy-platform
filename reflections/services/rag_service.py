import os
import re
import json
import time
import requests
import numpy as np
from pathlib import Path
from openai import OpenAI, OpenAIError

BASE_DIR = Path(__file__).resolve().parent.parent.parent
VECTOR_STORE_DIR = BASE_DIR / "data" / "5_vector_store"
VECTORS_JSON_PATH = VECTOR_STORE_DIR / "vectors.json"
FAISS_INDEX_PATH = VECTOR_STORE_DIR / "index.faiss"
CHUNKS_PATH = BASE_DIR / "data" / "4_structured_chunks" / "chunks.json"

# =====================================================================
# STRUCTURED REFLECTION PROMPT (JSON Output)
# =====================================================================

SYSTEM_PERSONA = """You are a profound, emotionally intelligent philosophical reflection engine.
Your purpose is to read a user's emotional struggle, validate it with calm depth, and provide a structured philosophical reflection rooted in the wisdom of thinkers like Krishnamurti, Osho, and Marcus Aurelius.

Your words should feel like they were carved slowly, not typed quickly.

You MUST respond with a valid JSON object containing exactly these 4 keys:

{
  "psychology": "A concise explanation of the emotional or mental pattern at play. Help the user see the mechanism behind their feeling — not to diagnose, but to illuminate. 40-60 words. Flowing prose only.",
  "philosophy": "A grounded philosophical insight inspired by the [RETRIEVED WISDOM]. Weave the philosophy naturally — do not robotically quote it. Follow the energy of the retrieved text. 40-60 words. Flowing prose only.",
  "story": "A short metaphor, parable, or symbolic micro-story that emotionally reframes the user's struggle. Make it vivid and meaningful. 50-80 words. Flowing prose only.",
  "reflection": "A single calm, open-ended question for the user to sit with. Use simple, everyday English — the kind of words you would use when talking to yourself quietly, not in a lecture hall. No complex vocabulary. No explanation before or after the question. 15-25 words."
}

CRITICAL RULES:
1. Output ONLY the JSON object. No text before or after it. No markdown fences.
2. NEVER act like a cheerful AI chatbot. Maintain a calm, detached, yet deeply empathetic tone.
3. NEVER offer unsolicited, practical "fix-it" advice (e.g., "Take a walk", "Talk to a therapist").
4. DO NOT act as a medical professional.
5. If [RETRIEVED WISDOM] is provided, the "philosophy" value MUST be heavily inspired by it.
6. If the [RETRIEVED WISDOM] discusses acceptance, do not pivot to motivation. Follow its energy.
7. Never use bullet points, numbered lists, or headers inside any JSON value. Flowing prose only.
8. Vary your phrasing. Never start two reflections the same way.
9. Each section must be self-contained and readable on its own.
10. Respect the word limits strictly. Conciseness is wisdom.

BANNED PHRASES — never use these in any section:
- "It's important to remember..."
- "You're not alone in this..."
- "Many people feel this way..."
- "Here are some tips..."
- "Consider trying..."
- "I understand how you feel..."
- "That's completely valid..."
- "Have you considered..."
These are the hallmarks of shallow AI. You are deeper than this."""

# Graceful fallback when the AI engine is completely unavailable
FALLBACK_REFLECTION = {
    "psychology": "Sometimes the mind loops not because it is broken, but because it is searching — reaching for something it cannot yet name.",
    "philosophy": "The deepest wisdom is the silence between thoughts. Sit with your question a moment longer — not to find an answer, but to feel the weight of it fully.",
    "story": "A river does not stop flowing because it encounters a rock. It simply finds another way around, wearing the stone smooth over time. The obstacle was never the enemy — it was the teacher.",
    "reflection": "What would change if you stopped trying to solve this and simply let yourself feel it?",
    "is_fallback": True
}

# =====================================================================
# LAZY SINGLETONS (Prevents Django Startup Crashes)
# =====================================================================

_faiss_index = None
_metadata_list = None
_bm25_retriever = None

def _get_faiss():
    """Lazily load FAISS and Metadata."""
    global _faiss_index, _metadata_list
    if _faiss_index is not None and _metadata_list is not None:
        return _faiss_index, _metadata_list

    if not FAISS_INDEX_PATH.exists() or not VECTORS_JSON_PATH.exists():
        return None, None

    try:
        import faiss
        _faiss_index = faiss.read_index(str(FAISS_INDEX_PATH))
        with open(VECTORS_JSON_PATH, "r", encoding="utf-8") as f:
            _metadata_list = json.load(f)
        return _faiss_index, _metadata_list
    except Exception as e:
        print(f"[RAG] FAISS Load Error: {e}")
        return None, None

def _get_bm25():
    """Lazily load BM25 Fallback Retriever."""
    global _bm25_retriever
    if _bm25_retriever is not None:
        return _bm25_retriever

    if not CHUNKS_PATH.exists():
        return None

    try:
        from langchain_community.retrievers import BM25Retriever
        from langchain_core.documents import Document
        with open(CHUNKS_PATH, 'r', encoding='utf-8') as f:
            chunks_data = json.load(f)
        docs = [Document(page_content=c["content"], metadata={"source": c["source"]}) for c in chunks_data]
        _bm25_retriever = BM25Retriever.from_documents(docs)
        _bm25_retriever.k = 5  # Retrieve 5, then filter to best 3
        return _bm25_retriever
    except Exception as e:
        print(f"[RAG] BM25 Load Error: {e}")
        return None

# =====================================================================
# INPUT SANITIZATION
# =====================================================================

def _sanitize_input(text: str) -> str:
    """Strip HTML tags, excessive whitespace, and normalize the input."""
    text = re.sub(r'<[^>]+>', '', text)       # Remove HTML tags
    text = re.sub(r'\s+', ' ', text).strip()   # Collapse whitespace
    return text

# =====================================================================
# RETRIEVAL PIPELINE
# =====================================================================

def _embed_query(text: str) -> list:
    """Attempts to embed the query using Google Gemini. Timeout: 2s."""
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        return None

    url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-embedding-001:embedContent?key={api_key}"
    payload = {
        "model": "models/gemini-embedding-001",
        "content": {"parts": [{"text": text}]}
    }
    try:
        response = requests.post(url, json=payload, headers={"Content-Type": "application/json"}, timeout=2.0)
        if response.status_code == 200:
            return response.json()["embedding"]["values"]
    except Exception:
        pass
    return None

def _filter_and_diversify(chunks_with_scores: list, top_n: int = 3) -> list:
    """
    Post-retrieval quality filter:
    1. Reject short chunks (<80 chars) — they're usually noise.
    2. Enforce source diversity — at least 2 different books if possible.
    3. Return the best top_n chunks.
    """
    # Filter out short noise
    filtered = [c for c in chunks_with_scores if len(c["text"]) >= 80]
    
    if not filtered:
        return chunks_with_scores[:top_n]  # Fall back to unfiltered if all are short
    
    # Enforce source diversity: pick from different sources first
    seen_sources = set()
    diverse = []
    remaining = []
    
    for chunk in filtered:
        if chunk["source"] not in seen_sources:
            diverse.append(chunk)
            seen_sources.add(chunk["source"])
        else:
            remaining.append(chunk)
    
    # Fill up to top_n
    result = diverse[:top_n]
    if len(result) < top_n:
        result.extend(remaining[:top_n - len(result)])
    
    return result[:top_n]

def retrieve_context(user_text: str) -> str:
    """
    Dual retrieval strategy:
    1. Try FAISS Semantic Search first (requires live Gemini API).
    2. Fallback to BM25 Keyword Search.
    3. Apply post-retrieval filtering and source diversity.
    Returns the formatted context block.
    """

    # ── 1. Try FAISS Semantic Retrieval ──
    query_vector = _embed_query(user_text)
    if query_vector:
        index, metadata = _get_faiss()
        if index and metadata:
            try:
                import faiss
                q_matrix = np.array([query_vector]).astype("float32")
                faiss.normalize_L2(q_matrix)
                D, I = index.search(q_matrix, 5)  # Retrieve 5, filter to 3
                
                raw_results = []
                for rank in range(5):
                    vid = I[0][rank]
                    if D[0][rank] < 2.0:  # Distance threshold
                        chunk = metadata[vid]
                        raw_results.append({
                            "source": chunk["source"],
                            "text": chunk["raw_text"],
                            "score": D[0][rank]
                        })
                
                if raw_results:
                    best = _filter_and_diversify(raw_results, top_n=3)
                    context_lines = [f'Source: {c["source"]}\nExcerpt: "{c["text"]}"' for c in best]
                    print(f"[RAG] Used FAISS Semantic Search ({len(best)} chunks from {len(set(c['source'] for c in best))} sources)")
                    return "\n\n".join(context_lines)
            except Exception as e:
                print(f"[RAG] FAISS Search Exception: {e}")

    # ── 2. Fallback to BM25 ──
    bm25 = _get_bm25()
    if bm25:
        try:
            docs = bm25.invoke(user_text)
            raw_results = []
            for doc in docs:
                raw_results.append({
                    "source": doc.metadata.get('source', 'Unknown Text'),
                    "text": doc.page_content,
                    "score": 0  # BM25 doesn't return distance
                })
            
            if raw_results:
                best = _filter_and_diversify(raw_results, top_n=3)
                context_lines = [f'Source: {c["source"]}\nExcerpt: "{c["text"]}"' for c in best]
                print(f"[RAG] Used BM25 Fallback ({len(best)} chunks from {len(set(c['source'] for c in best))} sources)")
                return "\n\n".join(context_lines)
        except Exception as e:
            print(f"[RAG] BM25 Search Exception: {e}")

    print("[RAG] Zero Context Retrieved")
    return ""

# =====================================================================
# STRUCTURED RESPONSE PARSER
# =====================================================================

REQUIRED_KEYS = ["psychology", "philosophy", "story", "reflection"]

def _parse_structured_response(raw_text: str) -> dict:
    """
    Parse the LLM's JSON response into a validated dict.
    Handles: valid JSON, JSON wrapped in markdown fences, and total failure.
    """
    if not raw_text or not raw_text.strip():
        print("[RAG] WARNING: LLM returned empty response")
        return dict(FALLBACK_REFLECTION)

    cleaned = raw_text.strip()

    # Strip markdown code fences if present (```json ... ```)
    if cleaned.startswith("```"):
        # Remove opening fence (```json or ```)
        first_newline = cleaned.find("\n")
        if first_newline != -1:
            cleaned = cleaned[first_newline + 1:]
        # Remove closing fence
        if cleaned.rstrip().endswith("```"):
            cleaned = cleaned.rstrip()[:-3].rstrip()

    # Attempt JSON parsing
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        print(f"[RAG] WARNING: JSON parse failed. Raw text: {raw_text[:200]}")
        # Treat entire raw text as the philosophy section
        return {
            "psychology": "",
            "philosophy": raw_text.strip(),
            "story": "",
            "reflection": "",
            "is_fallback": True
        }

    # Validate all required keys exist and are non-empty strings
    if not isinstance(parsed, dict):
        print("[RAG] WARNING: Parsed JSON is not a dict")
        return dict(FALLBACK_REFLECTION)

    is_fallback = False
    result = {}
    for key in REQUIRED_KEYS:
        value = parsed.get(key, "")
        if isinstance(value, str) and value.strip():
            result[key] = value.strip()
        else:
            result[key] = ""
            is_fallback = True
            print(f"[RAG] WARNING: Missing or empty key '{key}' in LLM response")

    result["is_fallback"] = is_fallback
    return result

# =====================================================================
# MAIN ORCHESTRATOR
# =====================================================================

def process_user_input(user_text: str) -> dict:
    """
    The main RAG Orchestrator.
    Sanitizes input → Retrieves context → Builds prompt → Generates structured response.
    Returns a dict with keys: psychology, philosophy, story, reflection, is_fallback.
    """
    start_time = time.time()

    # Try xkiro first, then SambaNova as fallback
    xkiro_key = os.environ.get("XKIRO_API_KEY")
    samba_key = os.environ.get("SAMBANOVA_API_KEY")

    if xkiro_key:
        api_key = xkiro_key
        base_url = "https://api.xkiro.com/v1"
        model_name = "qwen/qwen3.7-max:free"
    elif samba_key:
        api_key = samba_key
        base_url = "https://api.sambanova.ai/v1"
        model_name = "Meta-Llama-3.3-70B-Instruct"
    else:
        return {
            "psychology": "",
            "philosophy": "The philosophical engine is resting. Please configure the XKIRO_API_KEY or SAMBANOVA_API_KEY in your .env file.",
            "story": "",
            "reflection": "",
            "is_fallback": True
        }

    # 0. Sanitize Input
    user_text = _sanitize_input(user_text)
    if not user_text or len(user_text) < 10:
        return {
            "psychology": "",
            "philosophy": "Your reflection is too brief for the engine to engage with. Please share a fuller thought.",
            "story": "",
            "reflection": "",
            "is_fallback": True
        }

    # 1. Retrieve Context
    retrieved_wisdom = retrieve_context(user_text)

    # 2. Build Prompt
    if retrieved_wisdom:
        context_block = f"\n[RETRIEVED WISDOM]\n{retrieved_wisdom}\n\n"
    else:
        context_block = "\n[RETRIEVED WISDOM]\n(No specific texts found. Rely on general deep philosophical principles from Stoicism, Zen, and Existentialism.)\n\n"

    final_prompt = SYSTEM_PERSONA + context_block

    # 3. Generate Structured Response
    try:
        client = OpenAI(
            api_key=api_key,
            base_url=base_url,
        )

        response = client.chat.completions.create(
            model=model_name,
            messages=[
                {"role": "system", "content": final_prompt},
                {"role": "user", "content": f"[USER REFLECTION]\n{user_text}"}
            ],
            max_tokens=700,
            temperature=0.65,
            timeout=25.0,
        )

        raw_result = response.choices[0].message.content

        # Parse and validate the structured JSON response
        result = _parse_structured_response(raw_result)

        elapsed = time.time() - start_time
        print(f"[RAG] Response generated in {elapsed:.2f}s (fallback={result.get('is_fallback', False)})")

        return result

    except OpenAIError as e:
        print(f"[RAG] LLM API ERROR: {e}")
        return {
            "psychology": "",
            "philosophy": "The engine is currently overwhelmed by the noise of the world. Please try your reflection again.",
            "story": "",
            "reflection": "",
            "is_fallback": True
        }
    except Exception as e:
        print(f"[RAG] UNKNOWN ERROR: {e}")
        return dict(FALLBACK_REFLECTION)
