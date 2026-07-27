-- Run this once in the Neon SQL Editor (or via psql connected to your Neon DB).

-- Enables vector similarity search. Available on every Neon plan, no extra cost.
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS syllabus_chunks (
    id SERIAL PRIMARY KEY,
    class_grade INTEGER NOT NULL,       -- 1 through 12
    content TEXT NOT NULL,
    embedding VECTOR(768)               -- 768 = Gemini text-embedding-004's output size
);

-- Speeds up filtering by class before the similarity search runs.
CREATE INDEX IF NOT EXISTS idx_syllabus_chunks_grade ON syllabus_chunks (class_grade);

-- Speeds up the similarity search itself. Safe to add now even with only one
-- class loaded — it just won't have much to optimize yet.
CREATE INDEX IF NOT EXISTS idx_syllabus_chunks_embedding
    ON syllabus_chunks USING hnsw (embedding vector_cosine_ops);