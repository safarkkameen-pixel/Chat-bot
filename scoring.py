"""
GenExcel Psychometric Assessment — Scoring Engine
Implements spec section 4 (Scoring Model) and section 6.1 (Validity safeguards).
This module is deterministic and does NOT use the LLM — scoring must stay
scientifically traceable per the spec.
"""

from collections import defaultdict
from datetime import datetime, timezone

SCALE_MAX = {
    "emoji3": 2,
    "yesno3": 2,
    "freq4": 3,
    "likert5": 4,
    "forced_choice": None,  # handled separately
}

BAND_LABELS = [(0, 40, "emerging"), (40, 70, "developing"), (70, 101, "strong")]


def band_for_score(score: float) -> str:
    for lo, hi, label in BAND_LABELS:
        if lo <= score < hi:
            return label
    return "strong"


def code_response(item: dict, raw_value) -> int:
    """Convert a UI response into its numeric code (before reversal)."""
    scale = item["scale"]
    if scale == "forced_choice":
        # raw_value is 'A' or 'B'; caller handles trait-pole mapping separately.
        return None
    value = int(raw_value)
    if item.get("reverseScored"):
        value = SCALE_MAX[scale] - value
    return value


def score_band(item_bank: dict, responses: dict) -> dict:
    """
    item_bank: parsed JSON for one band (see items/*.json)
    responses: {item_id: raw_value}  raw_value is 0..scale_max, or 'A'/'B' for forced_choice
    Returns a dict of subscale + domain scores, plus validity flags.
    """
    items = {i["id"]: i for i in item_bank["items"]}

    # --- Validity safeguard: straight-lining check ---
    non_fc_values = [
        responses[iid] for iid, item in items.items()
        if iid in responses and item["scale"] != "forced_choice"
    ]
    straight_lined = False
    if len(non_fc_values) >= 5:
        most_common_count = max(non_fc_values.count(v) for v in set(non_fc_values))
        if most_common_count / len(non_fc_values) >= 0.9:
            straight_lined = True

    # --- Group scored (non forced-choice) items by subscale/domain ---
    subscale_raw = defaultdict(list)  # subscale -> list of coded values
    subscale_domain = {}
    forced_choice_picks = {}  # item id -> 'A' or 'B' (kept out of numeric scoring)

    answered_count = 0
    total_scoreable = 0

    for iid, item in items.items():
        if item["scale"] == "forced_choice":
            if iid in responses:
                forced_choice_picks[iid] = responses[iid]
            continue
        total_scoreable += 1
        if iid not in responses:
            continue
        answered_count += 1
        coded = code_response(item, responses[iid])
        subscale_raw[item["subscale"]].append(coded)
        subscale_domain[item["subscale"]] = item["domain"]

    completion_rate = answered_count / total_scoreable if total_scoreable else 0

    subscale_scores = {}
    for subscale, values in subscale_raw.items():
        scale_key = next(
            it["scale"] for it in items.values() if it["subscale"] == subscale
        )
        max_per_item = SCALE_MAX[scale_key]
        raw = sum(values)
        max_possible = len(values) * max_per_item
        normalized = round((raw / max_possible) * 100) if max_possible else 0
        subscale_scores[subscale] = {
            "score": normalized,
            "band": band_for_score(normalized),
            "domain": subscale_domain[subscale],
            "items_answered": len(values),
        }

    # --- Domain composites (mean of its subscales), min 70% completion rule ---
    domain_subscales = defaultdict(list)
    for subscale, data in subscale_scores.items():
        domain_subscales[data["domain"]].append(data["score"])

    domains = {}
    domain_names = {
        "PE": "personality",
        "EQ": "emotional_intelligence",
        "LS": "learning_style",
        "EF": "executive_function",
    }
    for code, name in domain_names.items():
        scores = domain_subscales.get(code, [])
        domain_items_total = sum(1 for it in items.values() if it["domain"] == code and it["scale"] != "forced_choice")
        domain_items_answered = sum(
            subscale_scores[s]["items_answered"]
            for s in subscale_scores if subscale_scores[s]["domain"] == code
        )
        if domain_items_total == 0 or domain_items_answered / domain_items_total < 0.7:
            domains[name] = None  # insufficient completion
            continue
        composite = round(sum(scores) / len(scores)) if scores else 0
        domains[name] = {
            "composite": composite,
            "band": band_for_score(composite),
            "subscales": {
                s: {"score": d["score"], "band": d["band"]}
                for s, d in subscale_scores.items() if d["domain"] == code
            },
        }

    # Learning style gets dominant_intelligences instead of a flat subscale readout
    if domains.get("learning_style"):
        ls_subscales = domains["learning_style"]["subscales"]
        ranked = sorted(ls_subscales.items(), key=lambda kv: kv[1]["score"], reverse=True)
        domains["learning_style"]["dominant_intelligences"] = [k for k, _ in ranked[:3]]

    confidence = round(completion_rate * (0.5 if straight_lined else 1.0), 2)

    return {
        "domains": domains,
        "forced_choice": forced_choice_picks,
        "flags": {
            "low_confidence": straight_lined or completion_rate < 0.7,
            "straight_lined": straight_lined,
        },
        "confidence": confidence,
        "completion_rate": round(completion_rate, 2),
    }


def build_aure_object(student_id: str, band: str, class_grade: int, score_result: dict) -> dict:
    """Assemble the AURE output schema per spec section 7."""
    domains = score_result["domains"]

    hints = {"preferred_modalities": [], "support_focus": []}
    if domains.get("learning_style"):
        hints["preferred_modalities"] = domains["learning_style"].get("dominant_intelligences", [])[:2]
    if domains.get("executive_function"):
        for s, d in domains["executive_function"]["subscales"].items():
            if d["band"] == "emerging":
                hints["support_focus"].append(s.replace("_", " "))
    if domains.get("emotional_intelligence"):
        for s, d in domains["emotional_intelligence"]["subscales"].items():
            if d["band"] == "emerging":
                hints["support_focus"].append(s.replace("_", " "))

    return {
        "schema_version": "1.0",
        "student_id": student_id,
        "band": band,
        "class_grade": class_grade,
        "completed_at": datetime.now(timezone.utc).isoformat(),
        "confidence": score_result["confidence"],
        "domains": domains,
        "personalisation_hints": hints,
        "flags": {
            "low_confidence": score_result["flags"]["low_confidence"],
            "wellbeing_review_suggested": False,  # never inferred here; separate clinical pathway only
        },
    }
