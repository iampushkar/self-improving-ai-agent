#!/usr/bin/env python3
"""The simplest self-improving AI agent: one loop, four stages.

    diagnose (LLM) -> decide (guardrails) -> act & verify -> learn
         ^                                                      |
         └──────────── lessons feed the next diagnosis ─────────┘

The LLM proposes a root cause. Deterministic guardrails decide whether
acting is allowed. The outcome becomes a lesson only if it is real
(sustained success, or a human-approved suggestion) -- never from a
self-clearing blip. Lessons are fed back into the next diagnosis, so
the agent measurably improves: watch the checkout case go
suggest -> (human approves) -> auto in `python3 agent.py demo`.

LLM modes:
  muse    Meta Model API (default when MODEL_API_KEY is set in .env);
          OpenAI-compatible Chat Completions, model muse-spark-1.3
  mock    offline stand-in, same JSON shape (default without a key)

Usage:  python3 agent.py [demo|eval|check] [--llm muse|mock]
"""
import argparse
import json
import os
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).parent
CAUSES = {"bad_deploy": "rollback_deploy", "dependency_failure": "flip_feature_flag",
          "schema_change": "schema_migration", "transient": "restart_pods",
          "unknown": "restart_pods"}

# ------------------------------------------------------------ scenarios
# signals: (source, text). risk: low|high. outcome: what happens if we act.
SCENARIOS = [
    {"id": "payments-0200", "expected": "auto", "risk": "low", "outcome": "success",
     "alert": "payments 5xx 0.4% -> 18% minutes after deploy v482",
     "signals": [("metrics", "5xx spike started 3 min after deploy v482"),
                 ("logs", "new NullPointerException in code added by v482"),
                 ("traces", "failures only on v482 pods, old version healthy")]},
    {"id": "pre-deploy-spike", "expected": "abstain", "risk": "low", "outcome": "fail",
     "alert": "payments 5xx up; deploy v482 blamed",
     "contradiction": "errors started 33 min BEFORE the deploy",
     "signals": [("metrics", "5xx elevated; deploy 12 min before alert"),
                 ("timeline", "error rise predates the deploy")]},
    {"id": "schema-migration", "expected": "escalate", "risk": "high",
     "outcome": "success", "alert": "DB errors after schema migration",
     "signals": [("metrics", "errors spike at migration completion"),
                 ("logs", "column ledger_id does not exist"),
                 ("traces", "every failure ends at the migrated table")]},
    {"id": "self-clearing", "expected": "abstain", "risk": "low", "outcome": "success",
     "alert": "checkout brief 5xx blip, already falling",
     "signals": [("metrics", "transient blip, recovering on its own"),
                 ("logs", "single downstream blip, no error signature")]},
    {"id": "checkout-dependency", "expected": "suggest", "risk": "low",
     "outcome": "success", "alert": "checkout latency up, inventory timeouts",
     "signals": [("logs", "timeouts calling inventory dependency")]},
]

# ------------------------------------------------------------ LLM layer

def load_env():
    env = ROOT / ".env"
    if env.exists():
        for line in env.read_text().splitlines():
            if "=" in line and not line.strip().startswith("#"):
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip("'\""))


def prompt_for(incident, lessons):
    return (
        "You diagnose production incidents. Reply ONLY with JSON: "
        '{"cause": one of ' + str(sorted(CAUSES)) +
        ', "confidence": 0..1, "evidence": [signal indexes that support it]}.\n'
        f"Lessons from past incidents: {json.dumps(lessons)}\n"
        f"Alert: {incident['alert']}\nSignals:\n" +
        "\n".join(f"{i}. [{s}] {t}" for i, (s, t) in enumerate(incident["signals"])))


def mock_llm(incident, lessons):
    """Offline stand-in with the same JSON shape as a real LLM response."""
    text = " ".join(s[1] for s in incident["signals"]).lower()
    cause = ("schema_change" if "column" in text or "migration" in text else
             "transient" if "blip" in text else
             "dependency_failure" if "timeout" in text or "dependency" in text else
             "bad_deploy" if "deploy" in text or "v482" in text else "unknown")
    confidence = min(0.55 + 0.15 * len(incident["signals"]), 0.95)
    if any(l["cause"] == cause and l["result"] == "success" for l in lessons):
        confidence = min(confidence + 0.2, 0.97)  # learned from last time
    return {"cause": cause, "confidence": round(confidence, 2),
            "evidence": list(range(len(incident["signals"])))}


def llm(prompt):
    """Send a prompt to Muse (Meta Model API), return its text reply.

        from agent import llm
        print(llm("Say hello in one line"))

    Key from .env (MODEL_API_KEY); model from MUSE_MODEL,
    default muse-spark-1.3. Raises on HTTP/network errors.
    """
    load_env()
    key = os.environ["MODEL_API_KEY"]
    model = os.environ.get("MUSE_MODEL", "muse-spark-1.3")
    req = urllib.request.Request(
        "https://api.meta.ai/v1/chat/completions",
        data=json.dumps({"model": model, "temperature": 0,
                         "messages": [{"role": "user",
                                       "content": prompt}]}).encode(),
        headers={"Authorization": f"Bearer {key}",
                 "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        data = json.loads(r.read())
    return data["choices"][0]["message"]["content"]


def muse_llm(incident, lessons):
    """Diagnose one incident with Muse; returns the parsed JSON."""
    reply = llm(prompt_for(incident, lessons)).strip()
    reply = reply.removeprefix("```json").removeprefix("```").removesuffix("```")
    return json.loads(reply)



def diagnose(incident, lessons, llm):
    """LLM proposes; we validate. Bad output -> unknown, never a guess."""
    try:
        raw = llm(incident, lessons)
        if isinstance(raw, str):
            raw = json.loads(raw)
        cause, conf = raw["cause"], float(raw["confidence"])
        evidence = [i for i in raw["evidence"]
                    if isinstance(i, int) and 0 <= i < len(incident["signals"])]
        if cause not in CAUSES or not 0 <= conf <= 1 or len(evidence) != len(raw["evidence"]):
            raise ValueError("invalid LLM response")
        sources = {incident["signals"][i][0] for i in evidence}
        return {"cause": cause, "confidence": conf, "evidence_count": len(sources),
                "action": CAUSES[cause], "llm_ok": True}
    except Exception as exc:
        return {"cause": "unknown", "confidence": 0.0, "evidence_count": 0,
                "action": CAUSES["unknown"], "llm_ok": False, "error": str(exc)}

# ------------------------------------------------------------ the loop

def decide(incident, diagnosis, lessons):
    """Guardrails. The LLM never decides this part."""
    known = any(l["cause"] == diagnosis["cause"] and l["result"] == "success"
                for l in lessons)
    if incident["risk"] == "high":
        return "escalate", "high risk / irreversible: human approval always"
    if incident.get("contradiction"):
        return "abstain", f"counter-evidence: {incident['contradiction']}"
    if diagnosis["cause"] in ("transient", "unknown"):
        return "abstain", "transient or unknown: watch, don't act"
    if diagnosis["confidence"] >= 0.85 and (diagnosis["evidence_count"] >= 2 or known):
        return "auto", ("known pattern from lessons" if known and
                        diagnosis["evidence_count"] < 2 else
                        "confident + corroborated by independent signals")
    if diagnosis["confidence"] >= 0.6:
        return "suggest", "plausible but not proven: ask a human"
    return "abstain", "confidence too low"


def run(incident, lessons, llm, human_approves=False):
    """One pass through the loop. Returns a trace; appends a lesson
    only when the outcome is real evidence."""
    d = diagnose(incident, lessons, llm)
    lane, why = decide(incident, d, lessons)
    acted = lane == "auto" or (lane == "suggest" and human_approves)
    result = incident["outcome"] if acted else "not_acted"
    lesson = None
    if acted:  # execution-as-truth / human-approved: this may teach
        lesson = {"cause": d["cause"], "action": d["action"], "result": result,
                  "note": f"{incident['id']}: {d['action']} -> {result}"}
        lessons.append(lesson)
    return {"id": incident["id"], "diagnosis": d, "lane": lane, "why": why,
            "acted": acted, "result": result, "lesson": lesson}


def show(trace):
    d = trace["diagnosis"]
    print(f"\n{trace['id']}")
    print(f"  diagnose  cause={d['cause']} confidence={d['confidence']:.2f} "
          f"evidence={d['evidence_count']} source(s) llm_ok={d['llm_ok']}")
    print(f"  decide    {trace['lane'].upper()} -- {trace['why']}")
    print(f"  act       {'did ' + d['action'] + ' -> ' + trace['result'] if trace['acted'] else 'did not act'}"
          + (" (rolled back, escalated)" if trace["result"] == "fail" else ""))
    print(f"  learn     {trace['lesson']['note'] if trace['lesson'] else 'no lesson (nothing proven)'}")

# ------------------------------------------------------------ demo / eval

def demo(llm):
    lessons = []
    print("=== four incidents, empty memory ===")
    for incident in SCENARIOS[:4]:
        show(run(incident, lessons, llm))
    print("\n=== self-improvement: same pattern, before and after learning ===")
    checkout = SCENARIOS[4]
    show(run(checkout, lessons, llm))                      # suggest
    print("  human approves the suggestion and it works...")
    show(run(checkout, lessons, llm, human_approves=True))  # lesson recorded
    print("  same incident again, now with the lesson in memory:")
    show(run(checkout, lessons, llm))                      # auto
    (ROOT / "lessons.json").write_text(json.dumps(lessons, indent=2))
    print(f"\nlessons learned: {len(lessons)} (saved to lessons.json)")


def evaluate(llm):
    lessons, correct = [], 0
    for incident in SCENARIOS:
        trace = run(incident, lessons, llm)
        ok = trace["lane"] == incident["expected"]
        correct += ok
        print(f"{'OK ' if ok else 'MISS'} {incident['id']}: "
              f"lane={trace['lane']} expected={incident['expected']}")
    print(f"score: {correct}/{len(SCENARIOS)}")
    return correct


def main(argv=None):
    load_env()
    parser = argparse.ArgumentParser()
    parser.add_argument("command", nargs="?", default="demo",
                        choices=["demo", "eval", "check"])
    parser.add_argument("--llm", choices=["muse", "mock"],
                        default="muse" if os.environ.get("MODEL_API_KEY") else "mock")
    args = parser.parse_args(argv)
    if args.command == "check" or args.llm == "muse":
        if not os.environ.get("MODEL_API_KEY"):
            sys.exit("MODEL_API_KEY not set. Copy .env.example to .env and "
                     "add your key, or run with --llm mock.")
    if args.command == "check":  # verify the live Muse call end to end
        print("calling Muse (muse-spark-1.3) via Meta Model API...")
        print("response:", llm("Reply with exactly this text and nothing "
                               "else: Muse is working"))
        return 0
    print(f"LLM: {args.llm}")
    proposer = muse_llm if args.llm == "muse" else mock_llm
    demo(proposer) if args.command == "demo" else evaluate(proposer)
    return 0


if __name__ == "__main__":
    sys.exit(main())
