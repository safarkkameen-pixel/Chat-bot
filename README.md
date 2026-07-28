# GenExcel Psychometric Chatbot

Streamlit chatbot delivering the Class 1–12 psychometric onboarding assessment
for GenExcel, with a Gemini-powered conversational layer that:

- Helps students understand their own results, personalized to how they learn
- Answers questions about their class syllabus — strictly grounded in that
  syllabus content via Retrieval-Augmented Generation (RAG), stored in Neon
  PostgreSQL with pgvector
- Supports voice replay and voice input (free, browser-native, no extra API cost)

## Why it's built this way

The source spec is explicit about validity/traceability (straight-lining
checks, reverse-scored items, fixed interpretation bands, no clinical
labels). If an LLM is left free to phrase questions, judge answers, or
invent syllabus content, none of that holds up. So:

- **`items/*.json`** — the fixed, versioned item bank per band (Foundational,
  Preparatory, Middle, Secondary), transcribed from the spec's section 5.
- **`scoring.py`** — pure, deterministic scoring exactly per section 4 (coding,
  reversal, normalization, bands) and section 6.1 (straight-lining, min
  completion). No LLM calls in this file — unit-testable in isolation.
- **`app.py`** — Streamlit UI: quiz, results, and the unified chat. Gemini is
  called for conversational tone and for routing questions to the right
  source (results vs. syllabus) — never for scoring or for inventing
  syllabus content.
- **`db.py`** — Neon/pgvector connection and retrieval, shared by the app
  (read-only queries) and the admin ingestion script (writes).
- **`admin_ingest_syllabus.py`** — admin-only, run manually from a terminal.
  Students never upload or modify syllabus content themselves.

## Setup

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Configure `.env`

```
GOOGLE_API_KEY=your-key-from-ai-studio
NEON_DATABASE_URL=postgresql://user:password@host/dbname?sslmode=require
```

(A Neon connection string comes from [console.neon.tech](https://console.neon.tech) — free tier works, pgvector is included on every plan.)

### 3. Create the database schema (once)

Run the contents of `schema.sql` in the Neon SQL Editor. This enables the
`pgvector` extension and creates the `syllabus_chunks` table.

### 4. Load a class's syllabus (once per class, admin only)

```bash
python admin_ingest_syllabus.py "path/to/class9_syllabus.pdf" --grade 9
```

Extracts text, chunks it (~400 words), embeds each chunk with Gemini in
batches (with automatic retry on rate limits), and stores it in Neon tagged
with that class grade. Re-run with `--replace` to swap out a class's content
instead of appending to it. Repeat for other classes as PDFs become available
— nothing else needs to change.

### 5. Run the app

```bash
streamlit run app.py
```

## What's implemented

**Assessment**
- All 4 age bands, full item banks (23–33 items each) per the spec
- Age-appropriate response scales (emoji3 / yesno3 / freq4 / likert5 + forced-choice)
- Per-answer validation — Gene reacts to each answer as the student goes
- Scoring: raw → normalized (0–100) → Emerging/Developing/Strong bands
- Domain composites, dominant intelligences (top 3), forced-choice tracking
- Validity safeguards: straight-line detection, 70% minimum completion per domain
- AURE JSON output matching the spec's schema (section 7)
- Consent gate (proxy consent checkbox) before the quiz starts
- Results shown as domain cards (score, band, plain-language highlight)

**Chat (results + syllabus, unified)**
- One chat box auto-detects whether a question is about the student's
  results or their syllabus — no mode switching
- Syllabus answers are retrieval-augmented (RAG) via Neon + pgvector,
  filtered to the student's own class grade, strictly grounded — refuses
  rather than guessing when a topic isn't covered
- Explanation style (Simple / Detailed / Examples / Low-focus / Logical) is
  automatically derived from the student's own AURE profile, and styles combine
- Distress-signal detection redirects to a trusted adult, bypassing the AI
- If Gemini is unreachable, results questions still work via a local
  rule-based fallback; syllabus questions honestly say they need a live
  connection rather than guessing

**Voice (accessibility)**
- 🔊 / ⏹ — text-to-speech playback with a stop button, on quiz questions and
  chat replies (browser `speechSynthesis`, free, client-side)
- 🎤 — voice input that auto-fills the chat's text box (not the old
  copy-paste flow), built as a real two-way Streamlit component
  (`mic_component/`) using Streamlit's lightweight postMessage protocol —
  no npm/build tooling required

## What's intentionally NOT implemented yet (flag for your lead)

- **Session persistence** — quiz progress and chat history live in Streamlit's
  in-memory session state; a page refresh loses progress. `graph.py` (see
  below) demonstrates a resumable alternative.
- **`wellbeing_review_suggested` flag** — spec says this should route
  concerning SEL signals to a separate counsellor/parent pathway; currently
  hardcoded `false`. Needs careful, deliberate design (see spec §7.1, §8) —
  this should be a reviewed, deterministic rule, not an AI inference.
- **i18n / Malayalam-Arabic localisation** — item prompts are English-only.
- **Server-side scoring as source of truth** — scoring currently runs only
  where the app runs; a production deployment should duplicate it server-side.
- **Full syllabus coverage** — only Class 9 Science is loaded as of writing.
  Ingest the rest via `admin_ingest_syllabus.py` as PDFs become available.
- **DPDP-compliant encrypted storage** of raw psychometric responses (currently
  in-memory only, wiped on restart — syllabus content is the only thing
  persisted, in Neon).

## LangGraph version (`graph.py`)

`app.py` manages the assessment flow by hand (`st.session_state.stage` +
if/elif). `graph.py` is the same quiz flow expressed as a LangGraph state
machine instead:

```
greet -> consent --[no]--> end
            |--[yes]--> ask_item <-> (pause, wait for tap) --loop--> score -> END
```

Each question pauses the graph with `interrupt()` and hands control back to
the caller; the caller resumes it with `Command(resume=<answer>)`. Not
currently wired into the main app — it exists to demonstrate:

- **Resumability**: swap `MemorySaver()` for a persistent checkpointer
  (Postgres/Redis) and a student could close the app mid-assessment and pick
  up exactly where they left off.
- **A visual/inspectable flow**: the graph structure documents the assessment
  flow itself, instead of it being buried in if/elif.

Run the standalone smoke test (no Streamlit needed):

```bash
python3 graph.py
```

## Technology stack

| Layer | Technology | Purpose |
|---|---|---|
| UI framework | Streamlit | Entire chat-based student interface |
| LLM | Google Gemini (`gemini-flash-lite-latest`) | Conversational responses, mascot tone, syllabus/results routing |
| Embeddings | Gemini `gemini-embedding-001` | Vectors for syllabus chunks and student questions |
| Alt. orchestration | LangGraph | State-machine version of the quiz flow (`graph.py`) |
| Database | Neon (serverless PostgreSQL) | Stores syllabus chunks persistently |
| Vector search | pgvector | Cosine similarity search for syllabus retrieval |
| PDF processing | pypdf | Extracts text from syllabus PDFs |
| DB driver | psycopg 3 | Python ↔ PostgreSQL |
| Voice | Web Speech API (browser-native) | TTS + speech-to-text, free, client-side |
| Environment | python-dotenv | Loads secrets from `.env` |

## File map

```
genexcel_chatbot/
├── app.py                      # Streamlit app: quiz, results, unified chat
├── graph.py                    # LangGraph version of the quiz flow (standalone demo)
├── scoring.py                  # Deterministic scoring engine
├── db.py                       # Neon/pgvector connection + retrieval (shared)
├── admin_ingest_syllabus.py    # Admin-only: load a class syllabus PDF into Neon
├── schema.sql                  # Run once in the Neon SQL Editor
├── requirements.txt
├── .env.example                # Template — never commit your real .env
├── mic_component/
│   └── index.html              # Two-way voice-input Streamlit component
└── items/
    ├── foundational.json
    ├── preparatory.json
    ├── middle.json
    └── secondary.json
```

## Security notes

- `.env` (containing `GOOGLE_API_KEY` and `NEON_DATABASE_URL`) is git-ignored
  — never commit it. Rotate either key immediately if it's ever exposed
  (pasted in chat, screenshotted, committed by accident).
- Students never write to the database — only `admin_ingest_syllabus.py`
  inserts data, and it's never invoked from the Streamlit app itself.