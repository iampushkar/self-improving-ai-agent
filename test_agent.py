import json
import os
import unittest
import io
import urllib.error
import urllib.request
from unittest.mock import patch

from agent import diagnose, mock_proposer, muse_proposer, run
from llm import llm
from main import evaluate
from scenarios import SCENARIOS

BY_ID = {s["id"]: s for s in SCENARIOS}


class TestAgent(unittest.TestCase):
    def test_scenarios(self):
        self.assertEqual(evaluate(mock_proposer), len(SCENARIOS))

    def test_self_improvement(self):
        lessons, checkout = [], BY_ID["checkout-dependency"]
        self.assertEqual(run(checkout, lessons, mock_proposer)["lane"], "suggest")
        run(checkout, lessons, mock_proposer, human_approves=True)
        self.assertEqual(run(checkout, lessons, mock_proposer)["lane"], "auto")

    def test_no_lesson_from_self_clearing(self):
        lessons = []
        run(BY_ID["self-clearing"], lessons, mock_proposer)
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


    def test_muse_request_shape(self):
        seen = {}
        class FakeResponse:
            def __enter__(self): return self
            def __exit__(self, *a): pass
            def read(self):
                return json.dumps({"choices": [{"message": {"content":
                    '{"cause": "bad_deploy", "confidence": 0.91,'
                    ' "evidence": [0, 1, 2]}'}}]}).encode()
        def fake_urlopen(req, timeout=None):
            seen["url"] = req.full_url
            seen["auth"] = req.headers.get("Authorization")
            seen["body"] = json.loads(req.data)
            return FakeResponse()
        with patch.dict(os.environ, {"MODEL_API_KEY": "test-key"}), \
                patch.object(urllib.request, "urlopen", fake_urlopen):
            d = diagnose(BY_ID["payments-0200"], [], muse_proposer)
        self.assertEqual(seen["url"], "https://api.meta.ai/v1/chat/completions")
        self.assertEqual(seen["auth"], "Bearer test-key")
        self.assertEqual(seen["body"]["model"], "muse-spark-1.3")
        self.assertTrue(d["llm_ok"])
        self.assertEqual(d["cause"], "bad_deploy")
        self.assertEqual(seen["body"]["messages"][0]["content"][:10],
                         "You diagno")

    def test_llm_prompt_returns_text(self):
        class FakeResponse:
            def __enter__(self): return self
            def __exit__(self, *a): pass
            def read(self):
                return json.dumps({"choices": [{"message":
                    {"content": "Muse is working"}}]}).encode()
        with patch.dict(os.environ, {"MODEL_API_KEY": "test-key"}), \
                patch.object(urllib.request, "urlopen",
                             lambda req, timeout=None: FakeResponse()):
            self.assertEqual(llm("say hi"), "Muse is working")


    def test_llm_402_explains_billing(self):
        def fake_urlopen(req, timeout=None):
            raise urllib.error.HTTPError(
                req.full_url, 402, "Payment Required", {},
                io.BytesIO(b'{"error": "billing issue"}'))
        with patch.dict(os.environ, {"MODEL_API_KEY": "test-key"}), \
                patch.object(urllib.request, "urlopen", fake_urlopen):
            with self.assertRaises(RuntimeError) as caught:
                llm("say hi")
        self.assertIn("402", str(caught.exception))
        self.assertIn("dev.meta.ai/billing", str(caught.exception))


if __name__ == "__main__":
    unittest.main()
