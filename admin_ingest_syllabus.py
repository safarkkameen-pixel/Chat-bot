"""
admin_ingest_syllabus.py — ADMIN-ONLY. Run manually from your terminal.

Loads one class's syllabus PDF, chunks it, embeds each chunk with Gemini, and
stores it in the Neon `syllabus_chunks` table. Students never run this and
never see it — there is no upload option in the Streamlit app itself.

Setup (once):
    1. In the Neon SQL Editor, run schema.sql (see that file) to create the
       table and enable pgvector.
    2. Add NEON_DATABASE_URL and GOOGLE_API_KEY to your .env file.
    3. pip install -r requirements.txt

Usage:
    python admin_ingest_syllabus.py "C:\\path\\to\\class9_syllabus.pdf" --grade 9

Re-running for the same grade will ADD another copy of the chunks (it does
not delete old ones first) — use --replace to wipe that grade's existing
chunks before inserting the new ones.
"""

import argparse
import os
import sys

from dotenv import load_dotenv
from pypdf import PdfReader
import google.generativeai as genai

from db import db_connect, embed_documents_batch

load_dotenv()


def extract_pdf_text(pdf_path: str) -> str:
    reader = PdfReader(pdf_path)
    return "\n".join(page.extract_text() or "" for page in reader.pages)


def chunk_text(text: str, words_per_chunk: int = 400) -> list[str]:
    words = text.split()
    chunks = []
    for i in range(0, len(words), words_per_chunk):
        chunk = " ".join(words[i:i + words_per_chunk]).strip()
        if chunk:
            chunks.append(chunk)
    return chunks


def process_and_store_pdf(pdf_path: str, grade: int, replace: bool = False):
    api_key = os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        print("❌ GOOGLE_API_KEY not set in .env — needed to generate embeddings.")
        sys.exit(1)
    genai.configure(api_key=api_key)

    print(f"Reading {pdf_path}...")
    text = extract_pdf_text(pdf_path)
    if not text.strip():
        print("❌ No text extracted — is this a scanned/image-only PDF?")
        sys.exit(1)

    chunks = chunk_text(text)
    print(f"Split into {len(chunks)} chunks. Generating embeddings in batches "
          f"(this calls the Gemini API roughly {-(-len(chunks) // 20)} times, not {len(chunks)})...")

    embeddings = embed_documents_batch(genai, chunks, task_type="retrieval_document")
    if embeddings is None or len(embeddings) != len(chunks):
        print("❌ Embedding failed partway through — stopping. Nothing has been saved yet. "
              "Try running the command again; it starts fresh each time.")
        sys.exit(1)

    rows_to_insert = list(zip([grade] * len(chunks), chunks, embeddings))

    print(f"\nConnecting to Neon...")
    try:
        with db_connect() as conn:
            with conn.cursor() as cur:
                if replace:
                    cur.execute("DELETE FROM syllabus_chunks WHERE class_grade = %s", (grade,))
                    print(f"Cleared existing chunks for grade {grade}.")
                cur.executemany(
                    "INSERT INTO syllabus_chunks (class_grade, content, embedding) VALUES (%s, %s, %s::vector)",
                    rows_to_insert,
                )
            conn.commit()
    except Exception as e:
        print(f"❌ Database insert failed: {type(e).__name__}: {e}")
        sys.exit(1)

    print(f"✅ Stored {len(rows_to_insert)} chunks for Class {grade}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Load a class syllabus PDF into Neon for the RAG chatbot.")
    parser.add_argument("pdf_path", help="Path to the syllabus PDF file")
    parser.add_argument("--grade", type=int, required=True, choices=range(1, 13),
                         help="Class/standard this syllabus belongs to (1-12)")
    parser.add_argument("--replace", action="store_true",
                         help="Delete this grade's existing chunks before inserting new ones")
    args = parser.parse_args()

    process_and_store_pdf(args.pdf_path, args.grade, replace=args.replace)