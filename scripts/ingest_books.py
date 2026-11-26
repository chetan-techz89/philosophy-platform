import os
import json
import pdfplumber
from pathlib import Path
from langchain_text_splitters import RecursiveCharacterTextSplitter

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_PDF_DIR = BASE_DIR / "data" / "1_raw_pdfs"
EXTRACTED_DIR = BASE_DIR / "data" / "2_extracted_text"
CLEANED_DIR = BASE_DIR / "data" / "3_cleaned_text"
CHUNKS_DIR = BASE_DIR / "data" / "4_structured_chunks"

for d in [RAW_PDF_DIR, EXTRACTED_DIR, CLEANED_DIR, CHUNKS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

def extract_text_from_pdf(pdf_path):
    """Extract text using pdfplumber."""
    text_content = []
    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            page_text = page.extract_text()
            if page_text:
                text_content.append(page_text)
    return "\n\n".join(text_content)

def clean_text(raw_text):
    """Sanitize the raw text."""
    cleaned = raw_text.replace("-\n", "")
    cleaned = cleaned.replace("\r", "")
    return cleaned

def chunk_text(cleaned_text, source_name):
    """Split text into semantic chunks."""
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=700,
        chunk_overlap=100,
        length_function=len,
        separators=["\n\n", "\n", ".", " ", ""]
    )
    
    docs = text_splitter.create_documents([cleaned_text])
    
    structured_chunks = []
    for i, doc in enumerate(docs):
        chunk_data = {
            "chunk_id": f"{source_name}_chunk_{i}",
            "source": source_name,
            "content": doc.page_content.strip()
        }
        structured_chunks.append(chunk_data)
        
    return structured_chunks

def process_all_books():
    all_structured_chunks = []
    
    pdf_files = list(RAW_PDF_DIR.glob("*.pdf"))
    if not pdf_files:
        print(f"No PDFs found in {RAW_PDF_DIR}. Please add some and run again.")
        return
        
    for pdf_path in pdf_files:
        book_name = pdf_path.stem
        print(f"Processing: {book_name}...")
        
        print("  - Extracting text...")
        raw_text = extract_text_from_pdf(pdf_path)
        with open(EXTRACTED_DIR / f"{book_name}_raw.txt", "w", encoding="utf-8") as f:
            f.write(raw_text)
            
        print("  - Cleaning text...")
        cleaned_text = clean_text(raw_text)
        with open(CLEANED_DIR / f"{book_name}_cleaned.txt", "w", encoding="utf-8") as f:
            f.write(cleaned_text)
            
        print("  - Chunking text...")
        chunks = chunk_text(cleaned_text, book_name)
        all_structured_chunks.extend(chunks)
        print(f"  - Generated {len(chunks)} chunks.")

    final_output_path = CHUNKS_DIR / "chunks.json"
    with open(final_output_path, "w", encoding="utf-8") as f:
        json.dump(all_structured_chunks, f, indent=2, ensure_ascii=False)
        
    print(f"\nSuccessfully generated {len(all_structured_chunks)} total chunks.")
    print(f"Saved to: {final_output_path}")

if __name__ == "__main__":
    process_all_books()
