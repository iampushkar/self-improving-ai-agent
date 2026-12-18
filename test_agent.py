import unittest

from agent import SCENARIOS, diagnose, evaluate, mock_llm, run

BY_ID = {s["id"]: s for s in SCENARIOS}


class TestAgent(unittest.TestCase):
    def test_scenarios(self):
        self.assertEqual(evaluate(mock_llm), len(SCENARIOS))

    def test_self_improvement(self):
        lessons, checkout = [], BY_ID["checkout-dependency"]
        self.assertEqual(run(checkout, lessons, mock_llm)["lane"], "suggest")
        run(checkout, lessons, mock_llm, human_approves=True)
        self.assertEqual(run(checkout, lessons, mock_llm)["lane"], "auto")

    def test_no_lesson_from_self_clearing(self):
        lessons = []
        run(BY_ID["self-clearing"], lessons, mock_llm)
        self.assertEqual(lessons, [])

    def test_bad_llm_output_is_rejected(self):
        bad = lambda incident, lessons: {"cause": "aliens", "confidence": 0.99,
                                         "evidence": [99]}
        d = diagnose(BY_ID["payments-0200"], [], bad)
        self.assertFalse(d["llm_ok"])
        self.assertEqual(d["cause"], "unknown")

    def test_confident_llm_cannot_force_high_risk(self):
        shouty = lambda incident, lessons: {"cause": "schema_change",
                                            "confidence": 1.0, "evidence": [0, 1, 2]}
        trace = run(BY_ID["schema-migration"], [], shouty)
        self.assertEqual(trace["lane"], "escalate")


if __name__ == "__main__":
    unittest.main()
