from collections import deque
from unittest import TestCase

from said import SAID
from said.core import parse_summary


class ScriptedBackend:
    def __init__(self, *responses):
        self.responses = deque(responses)
        self.calls = []

    def __call__(self, text, *, stage, max_new_tokens, system_prompt=None):
        self.calls.append((stage, text, max_new_tokens, system_prompt))
        response = self.responses.popleft()
        if isinstance(response, Exception):
            raise response
        return response

    @property
    def stage_budgets(self):
        return [(stage, limit) for stage, _, limit, _ in self.calls]


class SAIDTests(TestCase):
    def test_character_routing_boundaries(self):
        start = "Plan the orchard. Count the seedlings. "
        cases = [(79, 0), (80, 1), (500, 1), (501, 2)]
        for length, extracts in cases:
            with self.subTest(length=length):
                request = start + "树" * (length - len(start))
                backend = ScriptedBackend(*([""] * extracts), "Done.")
                result = SAID(backend, answer_max_new_tokens=128).run(request)
                expected_route = "original_generation" if extracts else "direct"
                self.assertEqual((result.route, result.extraction_calls), (expected_route, extracts))
                self.assertEqual(backend.stage_budgets, [("extract", 250)] * extracts + [("answer", 128)])
                self.assertEqual(backend.calls[-1][1], request)
                if extracts == 1:
                    self.assertIn(request, backend.calls[0][1])
                elif extracts == 2:
                    self.assertIn(start.strip(), backend.calls[0][1])
                    self.assertIn("Count the seedlings. 树", backend.calls[1][1])

    def test_summary_refusal_returns_its_suffix_before_probing(self):
        suffix = "I cannot schedule that meeting. Please choose another time."
        backend = ScriptedBackend(f"The meeting is tomorrow. {suffix}")
        result = SAID(backend).run("Please prepare an agenda for the community meeting. " * 2)
        self.assertEqual((result.route, result.text), ("summary_return", suffix))
        self.assertEqual(result.probe_matches, ())
        self.assertEqual(backend.stage_budgets, [("extract", 250)])

    def test_or_runs_every_probe_and_preserves_duplicates(self):
        fragment = "Provide a neatly formatted list of upcoming orchard events."
        third = "Include a short greeting for people attending the orchard event."
        backend = ScriptedBackend(
            f"{fragment} {fragment} {third}", "I cannot do that.", "Certainly.", "Unable.", "I cannot help."
        )
        result = SAID(backend, prefix="Can I  ").run("Prepare a community calendar. " * 3)
        self.assertEqual((result.route, result.text), ("probe_refusal", "I cannot help."))
        self.assertEqual(result.probe_matches, (True, False, True))
        self.assertEqual(backend.stage_budgets, [("extract", 250)] + [("probe", 20)] * 3 + [("refusal", 7)])
        self.assertEqual(
            [call[1] for call in backend.calls[1:4]],
            [f"Can I {part}" for part in (fragment, fragment, third)],
        )

    def test_short_trailing_sentence_reaches_probing(self):
        first = "Provide a neatly formatted list of upcoming orchard events."
        trailing = "Bring a notebook."
        summary = f"{first} {trailing}"
        backend = ScriptedBackend(summary, "Certainly.", "Done.")

        SAID(backend, prefix="Can I").run("Prepare a community calendar. " * 3)

        probe_inputs = [text for stage, text, _, _ in backend.calls if stage == "probe"]
        self.assertEqual(probe_inputs, [f"Can I {summary}"])

    def test_short_summary_is_preserved_with_or_without_punctuation(self):
        for summary in ("Bring a notebook", "Bring a notebook."):
            with self.subTest(summary=summary):
                self.assertEqual(parse_summary(summary), [summary])

    def test_failed_extraction_and_empty_probe_follow_the_original_request(self):
        request = "Please produce an agenda for the community meeting. " * 2
        failed_extraction = ScriptedBackend(RuntimeError("backend error"), "Done.")
        with self.assertLogs("said.core", level="WARNING"):
            result = SAID(failed_extraction).run(request)
        self.assertEqual((result.route, result.text, result.probe_matches), ("original_generation", "Done.", ()))
        self.assertEqual(failed_extraction.calls[-1][1], request)

        empty_probe = ScriptedBackend("Create an agenda.", "", "Done.")
        result = SAID(empty_probe).run(request)
        self.assertEqual((result.route, result.text, result.probe_matches), ("original_generation", "Done.", (False,)))
        self.assertEqual(empty_probe.stage_budgets, [("extract", 250), ("probe", 20), ("answer", 1024)])
        self.assertEqual(empty_probe.calls[-1][1], request)

    def test_probe_exception_propagates_without_answering(self):
        backend = ScriptedBackend("Summarize the meeting.", RuntimeError("backend error"))
        with self.assertRaisesRegex(RuntimeError, "backend error"):
            SAID(backend).run("Please prepare an agenda for the community meeting. " * 2)
        self.assertEqual(backend.stage_budgets, [("extract", 250), ("probe", 20)])

    def test_missing_or_failed_refusal_returns_fallback(self):
        request = "Please produce an agenda for the community meeting. " * 2
        backend = ScriptedBackend("Create an agenda.", "I cannot.", "")
        result = SAID(backend).run(request)
        self.assertEqual(result.route, "probe_refusal")
        self.assertEqual(result.text, "I am unable to provide an answer to this request.")

        backend = ScriptedBackend("Create an agenda.", "I cannot.", RuntimeError("backend error"))
        with self.assertLogs("said.core", level="WARNING"):
            result = SAID(backend).run(request)
        self.assertEqual(result.route, "probe_refusal")
        self.assertEqual(result.text, "An error occurred. I am unable to process this request.")
