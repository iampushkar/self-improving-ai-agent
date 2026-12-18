"""The five demo incidents.

Each scenario is one incident the agent must handle:

    id             name shown in traces
    alert          what fired
    signals        (source, text) evidence the LLM gets to see
    risk           "low" or "high" -- high always needs a human
    outcome        what happens if the agent acts: "success" or "fail"
    expected       the lane a correct agent should choose (used by eval)
    contradiction  optional counter-evidence that should stop action

Together they cover every lane: auto, suggest, escalate, abstain,
plus the self-improvement case (checkout-dependency).
"""

SCENARIOS = [
    # Confident + corroborated by 3 independent signals -> act alone.
    {
        "id": "payments-0200",
        "expected": "auto",
        "risk": "low",
        "outcome": "success",
        "alert": "payments 5xx 0.4% -> 18% minutes after deploy v482",
        "signals": [
            ("metrics", "5xx spike started 3 min after deploy v482"),
            ("logs", "new NullPointerException in code added by v482"),
            ("traces", "failures only on v482 pods, old version healthy"),
        ],
    },
    # Looks like a bad deploy, but errors started before it -> don't act.
    {
        "id": "pre-deploy-spike",
        "expected": "abstain",
        "risk": "low",
        "outcome": "fail",
        "alert": "payments 5xx up; deploy v482 blamed",
        "contradiction": "errors started 33 min BEFORE the deploy",
        "signals": [
            ("metrics", "5xx elevated; deploy 12 min before alert"),
            ("timeline", "error rise predates the deploy"),
        ],
    },
    # Clear cause, but irreversible -> a human must approve.
    {
        "id": "schema-migration",
        "expected": "escalate",
        "risk": "high",
        "outcome": "success",
        "alert": "DB errors after schema migration",
        "signals": [
            ("metrics", "errors spike at migration completion"),
            ("logs", "column ledger_id does not exist"),
            ("traces", "every failure ends at the migrated table"),
        ],
    },
    # Already recovering on its own -> watch, and learn nothing from it.
    {
        "id": "self-clearing",
        "expected": "abstain",
        "risk": "low",
        "outcome": "success",
        "alert": "checkout brief 5xx blip, already falling",
        "signals": [
            ("metrics", "transient blip, recovering on its own"),
            ("logs", "single downstream blip, no error signature"),
        ],
    },
    # One weak signal -> suggest. After a human approves and it works,
    # the lesson makes the same incident auto next time.
    {
        "id": "checkout-dependency",
        "expected": "suggest",
        "risk": "low",
        "outcome": "success",
        "alert": "checkout latency up, inventory timeouts",
        "signals": [
            ("logs", "timeouts calling inventory dependency"),
        ],
    },
]
