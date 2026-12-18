"""Exercise the real prompt builder and selection parser without sending requests."""
import unittest
from unittest.mock import patch

import httpx
from openai import APITimeoutError

import evaluate_rag
import semantic_search


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        first = dict(title="First", imdb_id="tt0000001", runtime_minutes=90, plot="A train ride.")
        second = dict(title="Second", imdb_id="tt0000002", runtime_minutes=80, plot="A boat ride.")
        self.matches = [(0.9, first), (0.8, second)]
        self.case = dict(query="a train journey", time_limit=500,
                         references={first["imdb_id"]: first["title"]})

    def outcome(self, reply):
        with patch.object(evaluate_rag, "retrieve", return_value=self.matches), \
                patch.object(semantic_search, "ask_groq", return_value=reply):
            return evaluate_rag.evaluate(self.case, "hybrid", True)["outcome"]

    def test_stages(self):
        self.assertEqual(self.outcome("[2, 1]"), "hit")
        self.assertEqual(self.outcome("[2]"), "selection miss")
        self.assertEqual(self.outcome("[]"), "selection miss")
        self.matches.pop(0)
        self.assertEqual(self.outcome("[1]"), "retrieval miss")

    def test_refusal(self):
        self.case["references"] = {}
        self.assertEqual(self.outcome("[]"), "correct refusal")
        self.assertEqual(self.outcome("[1]"), "false recommendation")
        for reply in ["", "{}", "[true]", "[0]", "[3]", "[1,2,1,2]"]:
            self.assertEqual(self.outcome(reply), "error")
        self.matches.clear()
        self.assertEqual(self.outcome("[]"), "empty pool")

    def test_timeout(self):
        self.case["references"] = {}
        timeout = APITimeoutError(request=httpx.Request("POST", "https://example.org"))
        with patch.object(evaluate_rag, "retrieve", return_value=self.matches), \
                patch.object(semantic_search, "ask_groq", side_effect=timeout):
            self.assertEqual(evaluate_rag.evaluate(self.case, "multi", True)["outcome"], "error")
