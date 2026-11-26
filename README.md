# 🪷 Philosophy Reflection Platform

A contemplative web application that transforms personal struggles into structured philosophical reflections. Powered by a RAG (Retrieval-Augmented Generation) pipeline that draws wisdom from Krishnamurti, Marcus Aurelius, and Osho.

![Django](https://img.shields.io/badge/Django-6.0-092E20?style=flat&logo=django)
![Python](https://img.shields.io/badge/Python-3.13-3776AB?style=flat&logo=python&logoColor=white)
![FAISS](https://img.shields.io/badge/FAISS-Semantic%20Search-blue?style=flat)

---

## How It Works

```
User writes a personal reflection
        │
        ▼
   Input Sanitization
        │
        ▼
   RAG Retrieval Pipeline
   ├── FAISS Semantic Search (primary)
   └── BM25 Keyword Search (fallback)
        │
        ▼
   LLM generates structured JSON response
   ├── Psychology   — The pattern beneath the feeling
   ├── Philosophy   — Insight grounded in retrieved wisdom
   ├── Story        — A symbolic micro-parable
   └── Reflection   — A calm, open-ended question
        │
        ▼
   Rendered on a styled result page
```

## Tech Stack

| Layer | Technology |
|---|---|
| **Web Framework** | Django 6.0 |
| **Semantic Search** | FAISS (Facebook AI Similarity Search) |
| **Keyword Fallback** | BM25 via LangChain |
| **Embeddings** | Google Gemini Embedding API |
| **LLM Inference** | xkiro / SambaNova (OpenAI-compatible) |
| **PDF Processing** | pdfplumber |
| **Text Splitting** | LangChain RecursiveCharacterTextSplitter |
| **Frontend** | Tailwind CSS + Django Templates |

## Setup

### Prerequisites

- Python 3.11+
- pip

### 1. Clone and Create Virtual Environment

```bash
git clone https://github.com/chetan-techz89/philosophy-platform.git
cd philosophy-platform

python -m venv venv
# Windows
venv\Scripts\activate
# macOS/Linux
source venv/bin/activate

pip install -r requirements.txt
```

### 2. Configure Environment Variables

```bash
cp .env.example .env
```

Open `.env` and fill in your API keys:

| Variable | Required | Purpose |
|---|---|---|
| `DJANGO_SECRET_KEY` | Yes | Django's cryptographic signing key |
| `XKIRO_API_KEY` | One of these | LLM inference (primary) |
| `SAMBANOVA_API_KEY` | One of these | LLM inference (fallback) |
| `GEMINI_API_KEY` | Yes | Embedding generation for semantic search |
| `OPENAI_API_KEY` | No | Optional, for alternative embeddings |

### 3. Build the Data Pipeline

Place your PDF books in `data/1_raw_pdfs/`, then run the pipeline:

```bash
# Step 1: Extract text from PDFs, clean it, and chunk it
python scripts/ingest_books.py

# Step 2: Generate embedding vectors via Gemini API
python scripts/generate_embeddings.py

# Step 3: Build the FAISS binary index
python scripts/build_faiss_index.py
```

### 4. Run the Server

```bash
python manage.py migrate
python manage.py runserver
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000) in your browser.

## Project Structure

```
philosophy_platform/
├── config/                 # Django project configuration
│   ├── settings.py
│   ├── urls.py
│   ├── wsgi.py
│   └── asgi.py
├── reflections/            # Main Django app
│   ├── views.py            # Home view and form handling
│   ├── forms.py            # Reflection input form
│   ├── urls.py             # App URL routing
│   └── services/
│       └── rag_service.py  # RAG orchestrator (retrieval + LLM)
├── scripts/                # Data pipeline scripts
│   ├── ingest_books.py     # PDF → text → chunks
│   ├── generate_embeddings.py  # Chunks → Gemini embeddings
│   ├── build_faiss_index.py    # Embeddings → FAISS index
│   └── build_vector_db.py     # Alternative: local FastEmbed pipeline
├── data/                   # Generated data (gitignored)
│   ├── 1_raw_pdfs/         # Source PDF books
│   ├── 2_extracted_text/   # Raw extracted text
│   ├── 3_cleaned_text/     # Cleaned text
│   ├── 4_structured_chunks/# JSON chunks
│   └── 5_vector_store/     # FAISS index + vectors
├── templates/              # Django HTML templates
├── static/css/             # Custom CSS animations
├── requirements.txt
├── manage.py
└── .env.example            # Environment variable template
```

## License

This project is for educational and personal use.

