"""
GenExcel Psychometric Assessment — LangGraph version

Same rules as before: item bank + scoring stay fixed/deterministic. LangGraph's
job here is only to manage the CONVERSATION FLOW as a state machine, and to
call Gemini (via langchain_google_genai) for mascot lines.

Flow:
    greet -> consent -> ask_item <-> (interrupt, wait for answer) -> [loop]
          -> score -> results

Each node reads/writes a shared `State` dict. `ask_item` uses LangGraph's
`interrupt()` to pause the graph and hand control back to the caller (e.g. the
Streamlit UI) until an answer is supplied — this is what gives you resumability
and human-in-the-loop for free, instead of hand-rolled st.session_state stages.

This file is runnable standalone (see `if __name__ == "__main__"` at the
bottom) for a terminal-based smoke test, and importable from app.py to drive
the same graph inside Streamlit.
"""

import json
import os
from pathlib import Path
from typing import TypedDict, Optional

from langgraph.graph import StateGraph, END
from langgraph.types import interrupt, Command
from langgraph.checkpoint.memory import MemorySaver
from langchain_google_genai import ChatGoogleGenerativeAI

from scoring import score_band, build_aure_object

ITEMS_DIR = Path(__file__).parent / "items"

BAND_BY_CLASS = {}
for c in range(1, 3): BAND_BY_CLASS[c] = "foundational"
for c in range(3, 6): BAND_BY_CLASS[c] = "preparatory"
for c in range(6, 9): BAND_BY_CLASS[c] = "middle"
for c in range(9, 13): BAND_BY_CLASS[c] = "secondary"


# ---------- Shared state that flows through every node ----------
class State(TypedDict):
    student_id: str
    class_grade: int
    band: str
    consent_given: bool
    item_index: int
    responses: dict
    last_message: str
    aure: Optional[dict]


def get_llm():
    api_key = os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        return None
    return ChatGoogleGenerativeAI(model="gemini-2.0-flash", google_api_key=api_key)


def gene_says(llm, instruction: str, fallback: str) -> str:
    if llm is None:
        return fallback
    try:
        resp = llm.invoke(
            f"You are Gene, a friendly mascot guiding a student through a short, "
            f"non-judgemental self-discovery questionnaire. One short warm sentence. {instruction}"
        )
        return resp.content.strip()
    except Exception:
        return fallback


def load_bank(band: str) -> dict:
    with open(ITEMS_DIR / f"{band}.json") as f:
        return json.load(f)


# ---------- Nodes ----------
def node_greet(state: State) -> State:
    llm = get_llm()
    band = BAND_BY_CLASS[state["class_grade"]]
    msg = gene_says(llm, "Greet the student for the start of the assessment.",
                     "Hi! I'm Gene 👋 Let's find out how you learn best — no right or wrong answers!")
    return {**state, "band": band, "last_message": msg}


def node_consent(state: State) -> State:
    # Pauses here; caller resumes with Command(resume=True/False)
    consent = interrupt({"type": "consent_request",
                          "message": "A parent/guardian needs to confirm consent before we continue."})
    return {**state, "consent_given": bool(consent)}


def node_ask_item(state: State) -> State:
    bank = load_bank(state["band"])
    items = bank["items"]
    idx = state["item_index"]
    item = items[idx]

    llm = get_llm()
    transition = ""
    if idx == 0 or items[idx - 1]["domain"] != item["domain"]:
        domain_label = {"PE": "your personality", "EQ": "your feelings",
                         "LS": "how you like to learn", "EF": "how you focus and plan"}[item["domain"]]
        transition = gene_says(llm, f"Tell the student we're moving to a short section about {domain_label}.",
                                f"Now let's talk about {domain_label}.") + " "

    # Pause the graph here; caller resumes with Command(resume=<answer>)
    answer = interrupt({
        "type": "item",
        "item_id": item["id"],
        "prompt": transition + item["prompt"],
        "scale": item["scale"],
        "options": bank["scale_options"].get(item["scale"]) or item.get("options"),
    })

    new_responses = {**state["responses"], item["id"]: answer}
    return {**state, "responses": new_responses, "item_index": idx + 1}


def route_after_item(state: State) -> str:
    bank = load_bank(state["band"])
    return "ask_item" if state["item_index"] < len(bank["items"]) else "score"


def route_after_consent(state: State) -> str:
    return "ask_item" if state["consent_given"] else "end_no_consent"


def node_score(state: State) -> State:
    bank = load_bank(state["band"])
    result = score_band(bank, state["responses"])
    aure = build_aure_object(state["student_id"], state["band"], state["class_grade"], result)
    llm = get_llm()
    msg = gene_says(llm, "Congratulate the student on finishing; remind them results show potential, not limits.",
                     "All done! 🎉 These results show your strengths and what you're still growing into.")
    return {**state, "aure": aure, "last_message": msg}


def node_no_consent(state: State) -> State:
    return {**state, "last_message": "No problem — come back once a parent/guardian has confirmed consent."}


# ---------- Build the graph ----------
def build_graph():
    g = StateGraph(State)
    g.add_node("greet", node_greet)
    g.add_node("consent", node_consent)
    g.add_node("ask_item", node_ask_item)
    g.add_node("score", node_score)
    g.add_node("end_no_consent", node_no_consent)

    g.set_entry_point("greet")
    g.add_edge("greet", "consent")
    g.add_conditional_edges("consent", route_after_consent,
                             {"ask_item": "ask_item", "end_no_consent": "end_no_consent"})
    g.add_conditional_edges("ask_item", route_after_item,
                             {"ask_item": "ask_item", "score": "score"})
    g.add_edge("score", END)
    g.add_edge("end_no_consent", END)

    # MemorySaver = in-process checkpointing so the graph can pause on
    # `interrupt()` and resume later with the same thread_id. Swap for a
    # persistent checkpointer (Postgres/Redis) in production for real
    # resumability across app restarts.
    return g.compile(checkpointer=MemorySaver())


# ---------- Terminal smoke test ----------
if __name__ == "__main__":
    graph = build_graph()
    config = {"configurable": {"thread_id": "demo-1"}}

    state = graph.invoke(
        {"student_id": "demo-student", "class_grade": 7, "band": "", "consent_given": False,
         "item_index": 0, "responses": {}, "last_message": "", "aure": None},
        config=config,
    )
    print("GENE:", state.get("last_message", ""))

    # Resume through consent
    state = graph.invoke(Command(resume=True), config=config)

    # Now the graph is paused at the first item's interrupt
    bank = load_bank(BAND_BY_CLASS[7])
    for item in bank["items"]:
        if item["scale"] == "forced_choice":
            answer = "A"
        else:
            answer = 1  # pretend the student always picks the 2nd option
        print("GENE asks:", item["prompt"])
        state = graph.invoke(Command(resume=answer), config=config)

    print("\nFinal message:", state["last_message"])
    print("Confidence:", state["aure"]["confidence"])
    print("Personality band:", state["aure"]["domains"]["personality"]["band"])
