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

from scoring import score_band, build_aure_object

ITEMS_DIR = Path(__file__).parent / "items"
GEMINI_MODEL = "g0emini-2.-flash"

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
    except Exception:
        return fallback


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
        for domain_key, domain_data in aure["domains"].items():
            if not domain_data:
                continue
            st.subheader(domain_key.replace("_", " ").title())
            st.write(f"Overall: **{domain_data['band'].title()}** ({domain_data['composite']}/100)")
            for sub, d in domain_data.get("subscales", {}).items():
                st.write(f"- {sub.replace('_', ' ').title()}: {d['band'].title()} ({d['score']})")
            if "dominant_intelligences" in domain_data:
                st.write("Top intelligences: " + ", ".join(
                    s.replace("_", " ").title() for s in domain_data["dominant_intelligences"]))

    with st.expander("Raw AURE JSON (for AI personalisation engine)"):
        st.json(aure)

    if st.button("Restart"):
        for k in list(st.session_state.keys()):
            if k != "api_key":
                del st.session_state[k]
        st.rerun()
