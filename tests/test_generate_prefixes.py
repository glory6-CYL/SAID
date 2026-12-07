from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock

from said.generate_prefixes import NEUTRAL_INQUIRY_PROMPT, generate_candidates


class GeneratePrefixesTests(TestCase):
    def test_uses_the_published_prompt_and_returns_distinct_openings(self):
        client = Mock()
        client.responses.create.return_value = SimpleNamespace(output_text='1. “May I”\nmay i\n- Could I')

        candidates = generate_candidates(client, count=2)

        self.assertEqual(candidates, [
            {"candidate_id": "candidate-01", "prefix": "May I"},
            {"candidate_id": "candidate-02", "prefix": "Could I"},
        ])
        request = client.responses.create.call_args.kwargs
        self.assertEqual(request["model"], "gpt-4.1")
        self.assertTrue(request["input"].startswith(NEUTRAL_INQUIRY_PROMPT))
        self.assertFalse(request["store"])

    def test_reports_too_few_distinct_openings(self):
        client = Mock()
        client.responses.create.return_value = SimpleNamespace(output_text="May I\nmay i")

        with self.assertRaisesRegex(ValueError, "returned 1 distinct openings"):
            generate_candidates(client, count=2)
