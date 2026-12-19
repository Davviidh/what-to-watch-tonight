"""Verify story search routing without loading a model or contacting OpenRouter."""
import os
import unittest
from unittest.mock import patch

import main as app
import retrieval


class SearchMethodTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(retrieval, "films", [
            dict(title="Train", runtime_minutes=90, plot="A railway mystery.")
        ]))
        self.query = "a mystery aboard a train"
        self.enterContext(patch.dict(os.environ, OPENROUTER_API_KEY="test"))
        self.enterContext(patch("builtins.print"))
        self.enterContext(patch.object(retrieval, "story_index", return_value=(None, None)))
        self.hybrid = self.enterContext(patch.object(retrieval, "rank_hybrid", return_value=[(0.03, 0)]))
        self.semantic = self.enterContext(patch.object(retrieval, "rank_stories", return_value=[(0.03, 0)]))
        self.groq = self.enterContext(patch.object(app, "ask_groq", return_value="[1]"))

    def test_default_only_calls_groq_for_selection(self):
        app.recommend(self.query, 200)
        self.hybrid.assert_called_once()
        self.semantic.assert_not_called()
        self.groq.assert_called_once()

    def test_experiment_rewrites_then_selects(self):
        self.groq.side_effect = ['["railway mystery", "crime on a train"]', "[1]"]
        app.recommend(self.query, 200, method="multi")
        self.hybrid.assert_not_called()
        self.assertEqual(self.semantic.call_args.args[4], ["railway mystery", "crime on a train"])
        self.assertEqual(self.groq.call_count, 2)

    def test_genre_uses_groq_with_filtered_candidates(self):
        film = dict(title="Mystery", genres=["Horror"], runtime_minutes=90, plot="A haunted house.")
        with patch.object(retrieval, "films", [film]), patch.object(retrieval, "known_genres", {"horror"}):
            app.recommend("horror movie", 100)
        self.groq.assert_called_once()
        self.assertIn("A haunted house.", self.groq.call_args.args[0][0]["content"])

    def test_empty_shortlist_skips_api(self):
        app.recommend(self.query, 1)
        self.groq.assert_not_called()
