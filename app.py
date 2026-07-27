"""
GenExcel Psychometric Assessment — Chatbot (Streamlit + Gemini)

Architecture:
- The item bank + scoring are fixed/deterministic (scoring.py) — this keeps the
  assessment scientifically traceable per the spec's validity requirements.
- Gemini is used ONLY for the conversational layer: "Gene" the mascot's
  greetings, transitions between domains, and the final encouraging summary.
  It never decides scores or paraphrases items in a way that changes their
  meaning — the actual item prompt shown is always the fixed one from the
  item bank, translated into a friendly single line by Gemini for tone only.

Run:
    pip install -r requirements.txt
    export GOOGLE_API_KEY="your-key-from-ai-studio"
    streamlit run app.py
"""

import json
import os
import uuid
from pathlib import Path

import streamlit as st
import google.generativeai as genai
from dotenv import load_dotenv

from scoring import score_band, build_aure_object
import streamlit.components.v1 as components


def _safe_js_string(text: str) -> str:
    """Escape text so it can be safely embedded inside a JS string literal."""
    return json.dumps(text)


def tts_button(text: str, key: str, label: str = "🔊"):
    """A small speaker button that reads `text` aloud using the browser's
    free, built-in Web Speech API (speechSynthesis). No API key, no cost,
    no server round-trip — works entirely client-side. Silently does nothing
    on browsers without speech support."""
    safe_text = _safe_js_string(text)
    components.html(
        f"""
        <button id="tts-{key}" style="
            background:none; border:1px solid rgba(127,127,127,0.3); border-radius:8px;
            padding:4px 10px; cursor:pointer; font-size:14px;">
            {label}
        </button>
        <script>
        document.getElementById("tts-{key}").addEventListener("click", function() {{
            if (!('speechSynthesis' in window)) {{ return; }}
            window.speechSynthesis.cancel();
            const utter = new SpeechSynthesisUtterance({safe_text});
            utter.rate = 0.95;
            window.speechSynthesis.speak(utter);
        }});
        </script>
        """,
        height=40,
    )


def voice_input_widget(key: str):
    """Mic button that transcribes speech to text using the browser's free
    Web Speech API. Streamlit HTML components can't send values straight back
    to Python without extra build tooling, so this shows the transcribed text
    with a 'Copy' button — paste it into the chat box below. Works in
    Chrome/Edge; shows an unsupported message elsewhere (e.g. Firefox, iOS)."""
    components.html(
        f"""
        <div>
            <button id="mic-{key}" style="
                background:none; border:1px solid rgba(127,127,127,0.3); border-radius:8px;
                padding:4px 10px; cursor:pointer; font-size:14px;">
                🎤 Speak your question
            </button>
            <div id="transcript-{key}" style="margin-top:8px; font-size:13px;"></div>
        </div>
        <script>
        const btn = document.getElementById("mic-{key}");
        const out = document.getElementById("transcript-{key}");
        const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
        if (!SpeechRecognition) {{
            btn.addEventListener("click", function() {{
                out.innerText = "Voice input isn't supported in this browser — try Chrome or Edge.";
            }});
        }} else {{
            const recognition = new SpeechRecognition();
            recognition.lang = "en-US";
            recognition.interimResults = false;
            btn.addEventListener("click", function() {{
                out.innerText = "Listening...";
                recognition.start();
            }});
            recognition.onresult = function(event) {{
                const text = event.results[0][0].transcript;
                out.innerHTML = '<b>Heard:</b> "' + text + '" ' +
                    '<button id="copy-{key}" style="margin-left:6px; cursor:pointer;">Copy</button>' +
                    '<div style="opacity:0.7; margin-top:4px;">Paste this into the chat box below.</div>';
                document.getElementById("copy-{key}").addEventListener("click", function() {{
                    navigator.clipboard.writeText(text);
                }});
            }};
            recognition.onerror = function(event) {{
                out.innerText = "Couldn't hear that — try again.";
            }};
        }}
        </script>
        """,
        height=110,
    )



load_dotenv()

ITEMS_DIR = Path(__file__).parent / "items"
GEMINI_MODEL = "gemini-flash-lite-latest"

st.set_page_config(page_title="GenExcel — Meet Gene", page_icon="🧬", layout="centered")

# ---------- Gemini setup ----------
def get_gemini_model():
    api_key = os.environ.get("GOOGLE_API_KEY") or st.session_state.get("api_key")
    if not api_key:
        return None
    genai.configure(api_key=api_key)
    return genai.GenerativeModel(GEMINI_MODEL)


def gemini_say(model, system_note: str, fallback: str) -> str:
    """Ask Gemini for a short, warm mascot line. Falls back to plain text if
    no API key is configured or the call fails, so the assessment always works."""
    if model is None:
        return fallback
    try:
        resp = model.generate_content(
            f"You are Gene, a friendly mascot guiding a school student through a "
            f"short self-discovery questionnaire (NOT a test, no right/wrong answers). "
            f"Keep it to one short, warm sentence, age-appropriate, no emoji spam. "
            f"{system_note}"
        )
        return resp.text.strip()
    except Exception as e:
        print(f"[gemini_say] Gemini call failed, using fallback: {type(e).__name__}: {e}")
        return fallback


# ---------- Results cards ----------
DOMAIN_META = {
    "personality": {"icon": "🧑‍🎨", "label": "Personality"},
    "emotional_intelligence": {"icon": "❤️", "label": "Emotional Intelligence"},
    "learning_style": {"icon": "🧠", "label": "Learning Style"},
    "executive_function": {"icon": "🎯", "label": "Executive Function"},
}

# One accent per band, ordered Strong -> Developing -> Emerging. Greens/ambers/violet
# (never red/orange-as-alarm) so "Emerging" always reads as a growth phase, not a deficit.
BAND_STYLE = {
    "strong": {"color": "#15803d", "rgb": "21,128,61", "icon": "✓"},
    "developing": {"color": "#b45309", "rgb": "180,83,9", "icon": "↗"},
    "emerging": {"color": "#6d28d9", "rgb": "109,40,217", "icon": "✦"},
}
BAND_ORDER = ["strong", "developing", "emerging"]

BAND_HIGHLIGHT_VERBS = {
    "strong": "Shines brightest in",
    "developing": "Is steadily growing in",
    "emerging": "Is just beginning to explore",
}


def subscale_highlight(domain_data: dict) -> str:
    """Deterministically summarize a domain's top 1-2 subscales in plain language.
    No Gemini call — this must stay reliable even without an API key."""
    subscales = domain_data.get("subscales", {})
    if not subscales:
        return "Not enough answers yet to highlight a strength here."
    ranked = sorted(subscales.items(), key=lambda kv: kv[1]["score"], reverse=True)
    top_names = " & ".join(name.replace("_", " ").title() for name, _ in ranked[:2])
    verb = BAND_HIGHLIGHT_VERBS.get(ranked[0][1]["band"], "Notable in")
    return f"{verb} {top_names}."


def render_snapshot_strip(domain_cards: list) -> None:
    """A quick 'at a glance' row of band counts above the detailed cards."""
    counts = {b: 0 for b in BAND_ORDER}
    for _, domain_data in domain_cards:
        counts[domain_data["band"]] = counts.get(domain_data["band"], 0) + 1
    chips = "".join(
        f"""<span style="display:inline-flex; align-items:center; gap:6px;
                          background:rgba({BAND_STYLE[b]['rgb']},0.15);
                          color:{BAND_STYLE[b]['color']}; font-weight:600;
                          padding:5px 14px; border-radius:999px; font-size:0.85rem;
                          margin:0 6px 6px 0;">
                {BAND_STYLE[b]['icon']} {count} {b.title()}
            </span>"""
        for b in BAND_ORDER if (count := counts[b]) > 0
    )
    st.markdown(f'<div style="margin-bottom:0.75rem;">{chips}</div>', unsafe_allow_html=True)


def render_domain_card(domain_key: str, domain_data: dict) -> None:
    meta = DOMAIN_META.get(domain_key, {"icon": "⭐", "label": domain_key.replace("_", " ").title()})
    style = BAND_STYLE.get(domain_data["band"], {"color": "#64748b", "rgb": "100,116,139", "icon": "•"})
    score = domain_data["composite"]
    with st.container(border=True):
        st.markdown(
            f"""
            <div style="display:flex; align-items:center; justify-content:space-between; flex-wrap:wrap; gap:8px;">
                <div style="font-size:1.1rem; font-weight:600;">{meta['icon']} &nbsp;{meta['label']}</div>
                <span style="display:inline-flex; align-items:center; gap:5px; background:{style['color']};
                             color:white; padding:3px 12px; border-radius:999px; font-size:0.8rem; font-weight:600;">
                    {style['icon']} {domain_data['band'].title()}
                </span>
            </div>
            <div style="display:flex; align-items:baseline; gap:6px; margin-top:0.9rem;">
                <span style="font-size:2.1rem; font-weight:700; line-height:1;">{score}</span>
                <span style="font-size:1rem; opacity:0.6;">/ 100</span>
            </div>
            <div style="margin-top:0.5rem; height:10px; border-radius:999px;
                        background:rgba({style['rgb']},0.15); overflow:hidden;">
                <div style="width:{score}%; height:100%; border-radius:999px; background:{style['color']};"></div>
            </div>
            <div style="margin-top:0.75rem; padding:0.5rem 0.75rem; border-radius:8px; font-size:0.9rem;
                        background:rgba({style['rgb']},0.10); border-left:3px solid {style['color']};">
                {subscale_highlight(domain_data)}
            </div>
            """,
            unsafe_allow_html=True,
        )


# ---------- Results chat ----------
DISTRESS_KEYWORDS = [
    "kill myself", "suicide", "want to die", "end my life", "hurt myself",
    "self harm", "self-harm", "cutting myself", "no reason to live",
    "nobody would care if i", "don't want to be here",
]


def contains_distress_signal(text: str) -> bool:
    lowered = text.lower()
    return any(kw in lowered for kw in DISTRESS_KEYWORDS)


# =========================================================================
# Syllabus RAG (Retrieval-Augmented Generation) — Neon PostgreSQL + pgvector
# =========================================================================
# Syllabus content lives in Neon, loaded ONLY by admin_ingest_syllabus.py.
# Students never upload anything here; this just queries the database,
# filtered to the student's own class grade.
from db import get_similar_chunks


# ---------- Personalization style, mapped from the existing AURE profile ----------
STYLE_INSTRUCTIONS = {
    "low_focus": "Keep the answer short and structured — use bullet points, not long paragraphs.",
    "detailed": "Give a step-by-step, thorough explanation.",
    "simple": "Use easy words and short sentences. Avoid jargon.",
    "logical": "Use structured, logical reasoning with clear steps.",
    "examples": "Include a real-life or simple concrete example.",
}


def determine_learning_styles(aure: dict) -> list[str]:
    """Maps the student's scored profile onto the 5 requested explanation
    styles. Styles can combine (e.g. a student can be both 'logical' and
    'examples'). Falls back to 'simple' if nothing else clearly applies —
    a safe, readable default rather than guessing."""
    domains = aure.get("domains", {}) or {}

    def band(domain_key, subscale_key):
        d = domains.get(domain_key)
        if not d:
            return None
        return (d.get("subscales", {}).get(subscale_key) or {}).get("band")

    styles = []
    if band("executive_function", "attention") == "emerging":
        styles.append("low_focus")
    if band("executive_function", "working_memory") == "strong":
        styles.append("detailed")
    if band("executive_function", "working_memory") == "emerging":
        styles.append("simple")
    if band("learning_style", "logical_mathematical") == "strong" or band("personality", "conscientiousness") == "strong":
        styles.append("logical")
    if any(band("learning_style", k) == "strong" for k in ("bodily_kinesthetic", "naturalist", "interpersonal")):
        styles.append("examples")

    if not styles:
        styles.append("simple")
    return list(dict.fromkeys(styles))  # dedupe, preserve order


def style_instructions_text(styles: list[str]) -> str:
    return " ".join(STYLE_INSTRUCTIONS[s] for s in styles if s in STYLE_INSTRUCTIONS)


def build_unified_chat_prompt(class_grade: int, aure: dict, syllabus_context: list[str],
                               history: list, user_message: str) -> str:
    aure_json = json.dumps(aure, indent=2)
    styles = determine_learning_styles(aure)
    style_text = style_instructions_text(styles)

    history_block = ""
    if history:
        lines = [f"{'Assistant' if role == 'assistant' else 'Student'}: {text}" for role, text in history]
        history_block = "\nConversation so far:\n" + "\n".join(lines) + "\n"

    syllabus_block = ""
    if syllabus_context:
        joined = "\n---\n".join(syllabus_context)
        syllabus_block = f"""
Relevant syllabus excerpts (Class {class_grade}):
{joined}
"""

    return f"""You are a friendly, supportive tutor chatting with a Class {class_grade} student.

Their learning profile (from a self-assessment): {aure_json}
Personalize how you explain things using these style rules: {style_text}

You can help with TWO different things — figure out which one the student's
message is actually about, and answer only that one:

1. Their quiz results — use the profile above as general context, in your own
   words, not exact quotes.
2. Their syllabus — ONLY if excerpts are provided below. For syllabus
   questions you MUST answer strictly and only from those excerpts.
   Do NOT use outside knowledge. Do NOT guess or fill in missing information.
   If the excerpts don't clearly answer the question, reply with exactly:
   "This topic is not clearly covered in your syllabus."
{syllabus_block}
If the student's message isn't about either their results or their syllabus,
say so plainly rather than guessing.

Answer format: start with a direct answer, then a short explanation, using
bullet points where helpful. Tone: friendly, supportive, non-judgmental, like
a good tutor. Keep it concise and age-appropriate.
{history_block}
Student's message: {user_message}"""



    aure_json = json.dumps(aure, indent=2)
    history_block = ""
    if history:
        lines = [f"{'Assistant' if role == 'assistant' else 'Student'}: {text}" for role, text in history]
        history_block = "\nConversation so far:\n" + "\n".join(lines) + "\n"
    return f"""You are an assistant chatting with a Class {class_grade} student about their
self-discovery quiz results.

Their quiz results: {aure_json}

Talk to the student naturally and warmly. Use their results as general context
for the conversation, but don't just quote scores back at them — analyze,
summarize, and connect ideas in your own words like a supportive coach would.

Keywords: warm, encouraging, natural language, strengths-first, "Emerging" =
growth not weakness, no diagnosis or clinical labels, no comparisons to other
students, short (2-4 sentences), age-appropriate, stay on-topic.
{history_block}
Student's message: {user_message}"""


def local_results_answer(aure: dict, user_message: str) -> str:
    """Rule-based answer used whenever Gemini isn't available. Assesses the
    question by keyword and answers directly from the student's AURE data, so
    the chat still gives a real, grounded answer instead of a canned apology."""
    domains = {k: v for k, v in aure.get("domains", {}).items() if v}
    if not domains:
        return "I don't have enough answers yet to talk about your results — try finishing the quiz first!"

    def label(key):
        return DOMAIN_META.get(key, {"label": key.replace("_", " ").title()})["label"]

    strong = [k for k, v in domains.items() if v["band"] == "strong"]
    developing = [k for k, v in domains.items() if v["band"] == "developing"]
    emerging = [k for k, v in domains.items() if v["band"] == "emerging"]
    lowered = user_message.lower()

    if any(w in lowered for w in ["strength", "good at", "best", "great at"]):
        if strong:
            return (f"Looking at your results, {' and '.join(label(k) for k in strong)} really "
                     "stand out as clear strengths for you right now — nice work!")
        top_key = max(domains, key=lambda k: domains[k]["composite"])
        return (f"Nothing's in 'Strong' yet, but {label(top_key)} is where you're doing best right "
                f"now: {subscale_highlight(domains[top_key]).lower()}")

    if any(w in lowered for w in ["weak", "bad at", "struggle", "worst", "not good at"]):
        if emerging:
            return (f"Nothing in your results is a weakness — {' and '.join(label(k) for k in emerging)} "
                     "just showed up as a growth opportunity, meaning it's an area you're only "
                     "just starting to build. That's normal and totally fine!")
        return "Nothing here reads as bad — your results are all strengths or things you're still growing into."

    if any(w in lowered for w in ["improve", "grow", "practice", "work on", "better at"]):
        focus = emerging or developing
        if focus:
            names = " and ".join(label(k) for k in focus)
            phrase = "a great place" if len(focus) == 1 else "great places"
            return f"{names} {'is' if len(focus) == 1 else 'are'} {phrase} to practice next — a little regular effort there tends to pay off."
        return "You're doing solidly across every area right now — keep doing what's working!"

    if "emerging" in lowered:
        return ("'Emerging' means a growth opportunity — a skill you're just starting to build, not "
                "something wrong with you. Everyone has a few areas like this!")
    if "developing" in lowered:
        return "'Developing' means you've got a solid base and are still growing stronger in that area."
    if "strong" in lowered:
        return "'Strong' means it's a clear strength for you right now — something you're already good at."

    if any(w in lowered for w in ["overall", "summary", "how did i do", "results mean", "tell me about"]):
        parts = []
        if strong:
            parts.append(f"strong in {', '.join(label(k) for k in strong)}")
        if developing:
            parts.append(f"developing nicely in {', '.join(label(k) for k in developing)}")
        if emerging:
            parts.append(f"just starting to grow in {', '.join(label(k) for k in emerging)}")
        return "Overall, you're " + "; ".join(parts) + " — every part of this shows potential, not limits!"

    return ("I can chat about what's shown in your results above — try asking things like "
            "\"what's one of my strengths?\" or \"what does Emerging mean?\"")


def results_chat_reply(model, class_grade: int, aure: dict, history: list, user_message: str) -> str:
    if contains_distress_signal(user_message):
        return ("It sounds like something's really bothering you. I'm not the right one "
                "to help with that — please talk to a parent, teacher, or another adult "
                "you trust right away. They care about you and want to help.")

    if model is not None:
        syllabus_context = get_similar_chunks(genai, user_message, class_grade)
        prompt = build_unified_chat_prompt(class_grade, aure, syllabus_context, history, user_message)
        try:
            resp = model.generate_content(prompt)
            return resp.text.strip()
        except Exception as e:
            print(f"[results_chat_reply] Gemini call failed, falling back to local analysis: "
                  f"{type(e).__name__}: {e}")
    else:
        print("[results_chat_reply] No Gemini model configured (missing API key), using local analysis.")

    # No live Gemini connection: retrieval needs an embedding call, which
    # needs the API, so we can't query the syllabus database here either.
    # Results questions still work via the local rule-based fallback.
    return local_results_answer(aure, user_message)


# ---------- Band selection ----------
BAND_BY_CLASS = {}
for cls in range(1, 3):
    BAND_BY_CLASS[cls] = "foundational"
for cls in range(3, 6):
    BAND_BY_CLASS[cls] = "preparatory"
for cls in range(6, 9):
    BAND_BY_CLASS[cls] = "middle"
for cls in range(9, 13):
    BAND_BY_CLASS[cls] = "secondary"


def load_band(band_name: str) -> dict:
    with open(ITEMS_DIR / f"{band_name}.json") as f:
        return json.load(f)


# ---------- Session state ----------
def init_state():
    st.session_state.setdefault("stage", "welcome")  # welcome -> consent -> quiz -> results
    st.session_state.setdefault("class_grade", None)
    st.session_state.setdefault("responses", {})
    st.session_state.setdefault("item_index", 0)
    st.session_state.setdefault("student_id", str(uuid.uuid4()))
    st.session_state.setdefault("chat_log", [])
    st.session_state.setdefault("results_chat_log", [])



init_state()
model = get_gemini_model()

st.title("🧬 GenExcel")
st.caption("Chat with Gene to help us understand how you learn best.")

with st.sidebar:
    st.subheader("Setup")
    key_input = st.text_input("Gemini API key (from Google AI Studio)", type="password",
                               value=st.session_state.get("api_key", ""))
    if key_input:
        st.session_state["api_key"] = key_input
        model = get_gemini_model()
    st.caption("Without a key, Gene still works using plain-text prompts (no LLM warmth layer).")

# ---------- Stage: Welcome ----------
if st.session_state.stage == "welcome":
    st.chat_message("assistant").write(
        gemini_say(model, "Greet the student and explain we'll ask about how they learn, feel, and play.",
                   "Hi! I'm Gene 👋 I'm going to ask you some fun questions about how you learn, feel, and play. There are no right or wrong answers!")
    )
    grade = st.selectbox("Which class are you in?", list(range(1, 13)), index=5)
    if st.button("Let's start!"):
        st.session_state.class_grade = grade
        st.session_state.band = BAND_BY_CLASS[grade]
        st.session_state.stage = "consent"
        st.rerun()

# ---------- Stage: Consent ----------
elif st.session_state.stage == "consent":
    st.chat_message("assistant").write(
        "Before we start: a parent or guardian needs to say it's okay for you to take this. "
        "This helps us keep your answers private and safe."
    )
    proxy = st.checkbox("I confirm a parent/guardian has agreed to this on my behalf (consent_proxy).")
    if st.button("I agree, continue", disabled=not proxy):
        st.session_state.consent_proxy = True
        st.session_state.stage = "quiz"
        st.session_state.item_bank = load_band(st.session_state.band)
        st.rerun()

# ---------- Stage: Quiz ----------
elif st.session_state.stage == "quiz":
    bank = st.session_state.item_bank
    items = bank["items"]
    idx = st.session_state.item_index

    # Replay chat history
    for role, text in st.session_state.chat_log:
        st.chat_message(role).write(text)

    if idx < len(items):
        item = items[idx]
        progress = idx / len(items)
        st.progress(progress, text=f"Question {idx + 1} of {len(items)}")

        # Domain transition line (only when domain changes)
        if idx == 0 or items[idx - 1]["domain"] != item["domain"]:
            domain_label = {"PE": "your personality", "EQ": "your feelings",
                             "LS": "how you like to learn", "EF": "how you focus and plan"}[item["domain"]]
            transition = gemini_say(
                model, f"Tell the student we're now moving to a short section about {domain_label}.",
                f"Great! Now let's talk a bit about {domain_label}."
            )
            st.chat_message("assistant").write(transition)

        st.chat_message("assistant").write(item["prompt"])
        tts_button(item["prompt"], key=f"quiz_{item['id']}")

        if item["scale"] == "forced_choice":
            c1, c2 = st.columns(2)
            picked = None
            if c1.button(item["options"]["a"], key=f"a_{item['id']}"):
                picked = "A"
            if c2.button(item["options"]["b"], key=f"b_{item['id']}"):
                picked = "B"
            if picked:
                st.session_state.responses[item["id"]] = picked
                st.session_state.chat_log.append(("assistant", item["prompt"]))
                st.session_state.chat_log.append(
                    ("user", item["options"]["a"] if picked == "A" else item["options"]["b"])
                )
                st.session_state.item_index += 1
                st.rerun()
        else:
            options = bank["scale_options"][item["scale"]]
            cols = st.columns(len(options))
            for i, (col, label) in enumerate(zip(cols, options)):
                if col.button(label, key=f"{item['id']}_{i}"):
                    st.session_state.responses[item["id"]] = i
                    st.session_state.chat_log.append(("assistant", item["prompt"]))
                    st.session_state.chat_log.append(("user", label))
                    st.session_state.item_index += 1
                    st.rerun()
    else:
        st.session_state.stage = "results"
        st.rerun()

# ---------- Stage: Results ----------
elif st.session_state.stage == "results":
    bank = st.session_state.item_bank
    result = score_band(bank, st.session_state.responses)
    aure = build_aure_object(
        student_id=st.session_state.student_id,
        band=st.session_state.band,
        class_grade=st.session_state.class_grade,
        score_result=result,
    )

    st.chat_message("assistant").write(
        gemini_say(model, "Congratulate the student on finishing and tell them these results show their potential, not limits.",
                   "All done! 🎉 Remember — these results show your strengths and things you're still growing into, not fixed limits.")
    )

    if result["flags"]["low_confidence"]:
        st.warning("This attempt looks low-confidence (too many identical answers or incomplete). "
                   "Consider a gentle re-take rather than surfacing the profile.")
    else:
        domain_cards = [(k, v) for k, v in aure["domains"].items() if v]
        render_snapshot_strip(domain_cards)
        for domain_key, domain_data in domain_cards:
            render_domain_card(domain_key, domain_data)

    with st.expander("Raw AURE JSON (for AI personalisation engine)"):
        st.json(aure)

    if not result["flags"]["low_confidence"]:
        st.divider()
        st.subheader("Ask about your results or your syllabus")
        st.caption("Your teacher has already loaded your class syllabus — just ask!")

        for i, (role, text) in enumerate(st.session_state.results_chat_log):
            st.chat_message(role).write(text)
            if role == "assistant":
                tts_button(text, key=f"reply_{i}")

        voice_input_widget(key="results_chat_mic")
        user_question = st.chat_input("Ask a question about your results...")
        if user_question:
            history = list(st.session_state.results_chat_log)
            st.session_state.results_chat_log.append(("user", user_question))
            reply = results_chat_reply(model, st.session_state.class_grade, aure, history, user_question)
            st.session_state.results_chat_log.append(("assistant", reply))
            st.rerun()

    if st.button("Restart"):
        for k in list(st.session_state.keys()):
            if k != "api_key":
                del st.session_state[k]
        st.rerun()