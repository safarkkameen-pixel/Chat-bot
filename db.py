"""
db.py — Neon PostgreSQL (pgvector) connection and retrieval for the syllabus RAG feature.

Used by:
- admin_ingest_syllabus.py (admin-only, run manually to load a class's syllabus)
- app.py (student-facing chat, read-only queries)

Students never write to this database — only admin_ingest_syllabus.py inserts data.
"""

import os
import time
import psycopg
from dotenv import load_dotenv

load_dotenv()

EMBEDDING_MODEL = "models/gemini-embedding-001"
EMBEDDING_DIM = 768  # gemini-embedding-001 defaults to 3072; we request 768
                      # via output_dimensionality to keep the schema compact


def db_connect():
    """Connects to Neon using NEON_DATABASE_URL from .env. Returns a psycopg
    connection, or raises a clear error if the URL isn't configured."""
    conn_str = os.environ.get("NEON_DATABASE_URL")
    if not conn_str:
        raise RuntimeError(
            "NEON_DATABASE_URL is not set. Add it to your .env file, e.g.\n"
            "NEON_DATABASE_URL=postgresql://user:password@host/dbname?sslmode=require"
        )
    return psycopg.connect(conn_str)


def _embed_with_retry(genai_module, call, max_retries: int = 5):
    """Calls `call` (a zero-arg function that makes the actual embed_content
    request), retrying with increasing waits if the API returns a rate-limit
    (429) error. Free-tier quotas are easy to hit when embedding many chunks
    back-to-back, so this keeps ingestion working without manual re-runs."""
    delay = 5
    for attempt in range(1, max_retries + 1):
        try:
            return call()
        except Exception as e:
            is_rate_limit = "429" in str(e) or "ResourceExhausted" in type(e).__name__
            if not is_rate_limit or attempt == max_retries:
                print(f"[embed] failed (attempt {attempt}/{max_retries}): {type(e).__name__}: {e}")
                return None
            print(f"[embed] rate-limited, waiting {delay}s before retry {attempt}/{max_retries}...")
            time.sleep(delay)
            delay = min(delay * 2, 60)
    return None


def embed_text(genai_module, text: str, task_type: str) -> list[float] | None:
    """Single-text embedding — used for query-time lookups (one question at
    a time), where rate limits are rarely an issue."""
    result = _embed_with_retry(
        genai_module,
        lambda: genai_module.embed_content(
            model=EMBEDDING_MODEL, content=text, task_type=task_type,
            output_dimensionality=EMBEDDING_DIM,
        ),
    )
    return result["embedding"] if result else None


def embed_documents_batch(genai_module, texts: list[str], task_type: str = "retrieval_document",
                           batch_size: int = 20, pause_between_batches: float = 2.0) -> list[list[float]] | None:
    """Embeds many chunks using fewer API calls (one call per batch instead
    of one per chunk), with a short pause between batches to stay under
    free-tier rate limits. Returns None if any batch fails after retries —
    the caller should not save a partial index."""
    all_embeddings = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        result = _embed_with_retry(
            genai_module,
            lambda b=batch: genai_module.embed_content(
                model=EMBEDDING_MODEL, content=b, task_type=task_type,
                output_dimensionality=EMBEDDING_DIM,
            ),
        )
        if result is None:
            return None
        all_embeddings.extend(result["embedding"])
        done = min(i + batch_size, len(texts))
        print(f"  embedded {done}/{len(texts)}")
        if done < len(texts):
            time.sleep(pause_between_batches)
    return all_embeddings


def get_similar_chunks(genai_module, query: str, class_grade: int, top_k: int = 3,
                        max_distance: float = 0.5) -> list[str]:
    """Embeds the student's question, then asks Postgres/pgvector for the
    closest-matching syllabus chunks — filtered to ONLY that student's class.
    Returns an empty list if nothing is close enough to be a real match, so
    the caller can honestly say the topic isn't covered rather than guessing.

    max_distance uses cosine distance (<=>), where 0 = identical, 2 = opposite.
    A lower value here means a stricter relevance requirement.
    """
    query_embedding = embed_text(genai_module, query, task_type="retrieval_query")
    if query_embedding is None:
        return []

    try:
        with db_connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT content, embedding <=> %s::vector AS distance
                    FROM syllabus_chunks
                    WHERE class_grade = %s
                    ORDER BY distance ASC
                    LIMIT %s
                    """,
                    (query_embedding, class_grade, top_k),
                )
                rows = cur.fetchall()
    except Exception as e:
        print(f"[get_similar_chunks] DB query failed: {type(e).__name__}: {e}")
        return []

    return [content for content, distance in rows if distance <= max_distance]