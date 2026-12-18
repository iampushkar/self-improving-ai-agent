#!/usr/bin/env python3
"""Command line entry point.

    python3 main.py check   verify the live Muse call (needs .env key)
    python3 main.py demo    run the demo incidents, watch it learn
    python3 main.py eval    score decisions against expected lanes

Add --llm mock to demo/eval to run offline without a key. With
MODEL_API_KEY in .env, demo/eval use Muse automatically.
"""
import argparse
import json
import os
import sys
from pathlib import Path

from agent import mock_proposer, muse_proposer, run
from llm import llm, load_env
from scenarios import SCENARIOS

ROOT = Path(__file__).parent


def show(trace):
    """Print one incident trace, stage by stage."""
    d = trace["diagnosis"]
    print(f"\n{trace['id']}")
    print(f"  diagnose  cause={d['cause']} confidence={d['confidence']:.2f} "
          f"evidence={d['evidence_count']} source(s) llm_ok={d['llm_ok']}")
    print(f"  decide    {trace['lane'].upper()} -- {trace['why']}")
    if trace["acted"]:
        print(f"  act       did {d['action']} -> {trace['result']}"
              + (" (rolled back, escalated)" if trace["result"] == "fail" else ""))
    else:
        print("  act       did not act")
    print(f"  learn     {trace['lesson']['note'] if trace['lesson'] else 'no lesson (nothing proven)'}")


def demo(proposer):
    """Four incidents with empty memory, then the learning story."""
    lessons = []
    print("=== four incidents, empty memory ===")
    for incident in SCENARIOS[:4]:
        show(run(incident, lessons, proposer))

    print("\n=== self-improvement: same pattern, before and after learning ===")
    checkout = SCENARIOS[4]
    show(run(checkout, lessons, proposer))                       # suggest
    print("  human approves the suggestion and it works...")
    show(run(checkout, lessons, proposer, human_approves=True))  # lesson recorded
    print("  same incident again, now with the lesson in memory:")
    show(run(checkout, lessons, proposer))                       # auto

    (ROOT / "lessons.json").write_text(json.dumps(lessons, indent=2))
    print(f"\nlessons learned: {len(lessons)} (saved to lessons.json)")


def evaluate(proposer):
    """Score the chosen lane against the expected lane per scenario."""
    lessons, correct = [], 0
    for incident in SCENARIOS:
        trace = run(incident, lessons, proposer)
        ok = trace["lane"] == incident["expected"]
        correct += ok
        print(f"{'OK ' if ok else 'MISS'} {incident['id']}: "
              f"lane={trace['lane']} expected={incident['expected']}")
    print(f"score: {correct}/{len(SCENARIOS)}")
    return correct


def check():
    """Verify the live Muse call end to end with one tiny prompt."""
    print("calling Muse (muse-spark-1.3) via Meta Model API...")
    print("response:", llm("Reply with exactly this text and nothing "
                           "else: Muse is working"))


def main(argv=None):
    load_env()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", nargs="?", default="demo",
                        choices=["demo", "eval", "check"])
    parser.add_argument("--llm", choices=["muse", "mock"],
                        default="muse" if os.environ.get("MODEL_API_KEY") else "mock",
                        help="muse = real LLM (needs MODEL_API_KEY), "
                             "mock = offline stand-in")
    args = parser.parse_args(argv)

    needs_key = args.command == "check" or args.llm == "muse"
    if needs_key and not os.environ.get("MODEL_API_KEY"):
        sys.exit("MODEL_API_KEY not set. Copy .env.example to .env and add "
                 "your key, or run with --llm mock.")

    if args.command == "check":
        check()
    else:
        print(f"LLM: {args.llm}")
        proposer = muse_proposer if args.llm == "muse" else mock_proposer
        demo(proposer) if args.command == "demo" else evaluate(proposer)
    return 0


if __name__ == "__main__":
    sys.exit(main())
