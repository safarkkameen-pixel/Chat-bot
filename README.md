# GenExcel Psychometric Chatbot — Prototype

Streamlit chatbot delivering the Class 1–12 psychometric onboarding assessment,
with Gemini (Google AI Studio) powering only the conversational "Gene" mascot
layer — not the scoring.

## Why split it this way

The source spec is explicit about validity/traceability (straight-lining checks,
reverse-scored items, fixed interpretation bands, no clinical labels). If an LLM
is left free to phrase questions or judge answers, none of that holds up. So:

- **`items/*.json`** — the fixed, versioned item bank per band (Foundational,
  Preparatory, Middle, Secondary), transcribed from your spec's section 5.
- **`scoring.py`** — pure, deterministic scoring exactly per section 4 (coding,
  reversal, normalization, bands) and section 6.1 (straight-lining, min
  completion). No LLM calls in this file — unit-testable in isolation.
- **`app.py`** — Streamlit UI. Gemini is called only for short mascot lines
  (greetings, section transitions, closing message). If no API key is set, it
  falls back to plain-text lines so the assessment still fully works.

## Setup

```bash
pip install -r requirements.txt
export GOOGLE_API_KEY="your-key-from-ai-studio"   # or paste it in the sidebar
streamlit run app.py
```

## What's implemented

- All 4 bands, full item banks (23–33 items each) as in the spec
- Age-appropriate response scales (emoji3 / yesno3 / freq4 / likert5 + forced-choice)
- Scoring: raw → normalized (0–100) → Emerging/Developing/Strong bands
- Domain composites, dominant intelligences (top 3), forced-choice tracking
- Validity safeguards: straight-line detection, 70% minimum completion per domain
- AURE JSON output matching your spec's schema (section 7)
- Consent gate (proxy consent checkbox) before the quiz starts

## What's intentionally NOT implemented yet (flag for your lead)

- **Persistence** — responses/profile aren't saved anywhere; add a DB write
  where `build_aure_object()` is called in `app.py`.
- **TTS for Foundational band** — spec calls this mandatory; not wired up.
- **`wellbeing_review_suggested` flag** — spec says this should route to a
  separate counsellor/parent pathway based on SEL signals; currently hardcoded
  `false`. This needs careful design (see spec §7.1, §8) — don't let an LLM
  infer this silently, it should be a reviewed, deterministic rule.
- **i18n / Malayalam-Arabic localisation**
- **Server-side scoring as source of truth** — this runs scoring client-side
  only; spec wants it duplicated server-side.
- **DPDP-compliant encrypted storage** of raw responses (currently in-memory
  Streamlit session state only, wiped on restart).

## LangGraph version (`graph.py`)

`app.py` manages the assessment flow by hand (`st.session_state.stage` +
if/elif). `graph.py` is the same flow expressed as a LangGraph state machine:

```
greet -> consent --[no]--> end
            |--[yes]--> ask_item <-> (pause, wait for tap) --loop--> score -> END
```

Each question pauses the graph with `interrupt()` and hands control back to
the caller; the caller resumes it with `Command(resume=<answer>)`. This is
what LangGraph is actually for here — not smarter conversation, but:

- **Resumability**: swap `MemorySaver()` for a persistent checkpointer
  (Postgres/Redis) and a student can close the app mid-assessment and pick up
  exactly where they left off — same `thread_id`, graph resumes automatically.
- **A visual/inspectable flow**: the graph structure (nodes + edges) *is* the
  documentation of the assessment flow, instead of being buried in if/elif.
- **Room to grow**: the spec's `wellbeing_review_suggested` routing (§7.1, §8)
  is a natural extra node + conditional edge later, without restructuring
  everything else.

Run the standalone smoke test (no Streamlit needed):

```bash
python3 graph.py
```

To wire it into Streamlit instead of `app.py`'s manual stages: call
`graph.invoke(...)` on first load, then on each button click call
`graph.invoke(Command(resume=<answer>), config={"configurable": {"thread_id": student_id}})`
and render whatever the graph is now paused on (check the `__interrupt__` key
in the returned state for the next question to show).

## File map

```
genexcel_chatbot/
├── app.py              # Streamlit chatbot UI (manual stage management)
├── graph.py             # Same flow as a LangGraph state machine
├── scoring.py           # Deterministic scoring engine
├── requirements.txt
└── items/
    ├── foundational.json
    ├── preparatory.json
    ├── middle.json
    └── secondary.json
```
