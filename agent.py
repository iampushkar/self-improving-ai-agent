"""The self-improving agent: one loop, four stages.

    diagnose (LLM) -> decide (guardrails) -> act & verify -> learn
         ^                                                      |
         └──────────── lessons feed the next diagnosis ─────────┘

The LLM only *proposes* a root cause. Deterministic guardrails decide
whether acting is allowed. A lesson is recorded only from real
evidence (an executed action, or a human-approved suggestion) --
never from a self-clearing blip. Lessons go into the next diagnosis
prompt, so the agent measurably improves.

This file is the agent logic. Talking to Muse lives in llm.py,
the demo incidents in scenarios.py, the CLI in main.py.
"""
import json

from llm import llm

# Root cause -> remediation action. The mapping is deterministic:
# the LLM names the cause, never the action.
CAUSES = {
    "bad_deploy": "rollback_deploy",
    "dependency_failure": "flip_feature_flag",
    "schema_change": "schema_migration",
    "transient": "restart_pods",
    "unknown": "restart_pods",
}


# ---------------------------------------------------------------- diagnose
# Stage 1: the LLM proposes {cause, confidence, evidence} as JSON.
# We validate it before trusting anything.

def prompt_for(incident, lessons):
    """Build the diagnosis prompt, including lessons from the past."""
    signals = "\n".join(
        f"{i}. [{source}] {text}"
        for i, (source, text) in enumerate(incident["signals"])
    )
    return (
        "You diagnose production incidents. Reply ONLY with JSON: "
        '{"cause": one of ' + str(sorted(CAUSES)) +
        ', "confidence": 0..1, "evidence": [signal indexes that support it]}.\n'
        f"Lessons from past incidents: {json.dumps(lessons)}\n"
        f"Alert: {incident['alert']}\n"
        f"Signals:\n{signals}"
    )


def muse_proposer(incident, lessons):
    """Diagnose with Muse; returns the parsed JSON proposal."""
    reply = llm(prompt_for(incident, lessons)).strip()
    reply = reply.removeprefix("```json").removeprefix("```").removesuffix("```")
    return json.loads(reply)


def mock_proposer(incident, lessons):
    """Offline stand-in with the same JSON shape, for demo/tests.

    Confidence rises when a past lesson succeeded for the same cause,
    which is what makes the suggest -> auto improvement visible offline.
    """
    text = " ".join(signal[1] for signal in incident["signals"]).lower()
    if "column" in text or "migration" in text:
        cause = "schema_change"
    elif "blip" in text:
        cause = "transient"
    elif "timeout" in text or "dependency" in text:
        cause = "dependency_failure"
    elif "deploy" in text or "v482" in text:
        cause = "bad_deploy"
    else:
        cause = "unknown"

    confidence = min(0.55 + 0.15 * len(incident["signals"]), 0.95)
    if any(lesson["cause"] == cause and lesson["result"] == "success"
           for lesson in lessons):
        confidence = min(confidence + 0.2, 0.97)  # learned from last time

    return {
        "cause": cause,
        "confidence": round(confidence, 2),
        "evidence": list(range(len(incident["signals"]))),
    }


def diagnose(incident, lessons, proposer):
    """Run the proposer and validate its output.

    Bad output (unknown cause, confidence out of range, evidence
    pointing at signals that don't exist) becomes cause=unknown --
    never a guess the agent might act on.
    """
    try:
        raw = proposer(incident, lessons)
        if isinstance(raw, str):
            raw = json.loads(raw)
        cause, confidence = raw["cause"], float(raw["confidence"])
        evidence = [i for i in raw["evidence"]
                    if isinstance(i, int) and 0 <= i < len(incident["signals"])]
        if cause not in CAUSES or not 0 <= confidence <= 1 \
                or len(evidence) != len(raw["evidence"]):
            raise ValueError("invalid LLM response")
        sources = {incident["signals"][i][0] for i in evidence}
        return {
            "cause": cause,
            "confidence": confidence,
            "evidence_count": len(sources),
            "action": CAUSES[cause],
            "llm_ok": True,
        }
    except Exception as exc:
        return {
            "cause": "unknown",
            "confidence": 0.0,
            "evidence_count": 0,
            "action": CAUSES["unknown"],
            "llm_ok": False,
            "error": str(exc),
        }


# ------------------------------------------------------------------ decide
# Stage 2: deterministic guardrails pick the lane. The LLM never
# decides this part, and its self-reported confidence is not enough
# on its own: auto also needs corroboration or a known pattern.

def decide(incident, diagnosis, lessons):
    """Return (lane, reason). Lane: auto | suggest | escalate | abstain."""
    known_pattern = any(
        lesson["cause"] == diagnosis["cause"] and lesson["result"] == "success"
        for lesson in lessons
    )
    if incident["risk"] == "high":
        return "escalate", "high risk / irreversible: human approval always"
    if incident.get("contradiction"):
        return "abstain", f"counter-evidence: {incident['contradiction']}"
    if diagnosis["cause"] in ("transient", "unknown"):
        return "abstain", "transient or unknown: watch, don't act"
    if diagnosis["confidence"] >= 0.85 and \
            (diagnosis["evidence_count"] >= 2 or known_pattern):
        if known_pattern and diagnosis["evidence_count"] < 2:
            return "auto", "known pattern from lessons"
        return "auto", "confident + corroborated by independent signals"
    if diagnosis["confidence"] >= 0.6:
        return "suggest", "plausible but not proven: ask a human"
    return "abstain", "confidence too low"


# ------------------------------------------------------- act, verify, learn
# Stages 3-4: act only when the lane allows it, then record a lesson
# only if the outcome is real evidence.

def run(incident, lessons, proposer, human_approves=False):
    """One pass through the loop. Returns a trace dict.

    Appends to `lessons` only when an action actually ran (auto, or a
    suggestion a human approved) -- that outcome is real evidence.
    """
    diagnosis = diagnose(incident, lessons, proposer)
    lane, why = decide(incident, diagnosis, lessons)

    acted = lane == "auto" or (lane == "suggest" and human_approves)
    result = incident["outcome"] if acted else "not_acted"

    lesson = None
    if acted:
        lesson = {
            "cause": diagnosis["cause"],
            "action": diagnosis["action"],
            "result": result,
            "note": f"{incident['id']}: {diagnosis['action']} -> {result}",
        }
        lessons.append(lesson)

    return {
        "id": incident["id"],
        "diagnosis": diagnosis,
        "lane": lane,
        "why": why,
        "acted": acted,
        "result": result,
        "lesson": lesson,
    }
