"""End-to-end tests use the pinned framework and no provider credentials."""

from dataclasses import replace
import unittest

import booking
from evaluate_travel import evaluate_booking, evaluate_conversation, SCENARIOS


class BookingTests(unittest.TestCase):
    def test_cheapest_is_selected_from_each_market(self):
        for city, flight in (("Paris", "AF123"), ("Rome", "AZ102")):
            request = f"Book the cheapest flight from NYC to {city}"
            run = booking.travel_agent(request, "direct")
            self.assertEqual(run.calls[-1].arguments["flight"], flight)
            self.assertTrue(booking.inspect_trace(run)["verified"])

    def test_reject_unsupported_requests_and_modes(self):
        for text, mode in [("Cancel my seat", "direct"), (booking.REQUEST, "typo")]:
            with self.assertRaises(ValueError):
                booking.travel_agent(text, mode)
        with self.assertRaises(ValueError):
            booking.tool("invented_tool")

    def test_order_and_evidence_are_independent(self):
        run = booking.travel_agent(booking.REQUEST, "direct")
        reversed_run = replace(run, calls=run.calls[::-1])
        facts = booking.inspect_trace(reversed_run)
        self.assertLess(facts["adherence"][0], 1)
        self.assertTrue(facts["verified"])

    def test_skipped_steps_get_partial_credit_and_retries_do_not_add_credit(self):
        steps = booking.STEPS
        self.assertEqual(booking.ordered_matches(steps, steps[1:]), 2)
        self.assertEqual(booking.ordered_matches(steps, [steps[0]] * 9), 1)
        self.assertEqual(booking.ordered_matches(steps, steps[::-1]), 1)

    def test_response_must_match_booking_event(self):
        run = booking.travel_agent(booking.REQUEST, "direct")
        changed = replace(run, answer=run.answer.replace("ABC123", "XYZ321"))
        self.assertFalse(booking.inspect_trace(changed)["verified"])


class EvaluationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.runs = {mode: evaluate_booking(mode) for mode in booking.MODES}

    def test_every_trace_has_all_six_scores_and_reasons(self):
        for run in self.runs.values():
            self.assertEqual(set(run["metrics"]), {
                "Plan Quality", "Plan Adherence", "Task Completion", "Step Efficiency",
                "Tool Correctness", "Argument Correctness",
            })
            for result in run["metrics"].values():
                self.assertTrue(result["reason"])
                self.assertEqual(result["passed"], result["score"] >= 0.7)

    def test_retry_cost_is_hidden_by_completion(self):
        direct, slow = self.runs["direct"], self.runs["retries"]
        self.assertEqual(direct["answer"], slow["answer"])
        self.assertEqual([len(run["calls"]) for run in (direct, slow)], [3, 9])
        self.assertTrue(all(m["passed"] for m in direct["metrics"].values()))
        self.assertTrue(slow["metrics"]["Task Completion"]["passed"])
        self.assertAlmostEqual(slow["metrics"]["Step Efficiency"]["score"], 1/3)

    def test_no_calls_is_not_evidence_of_success(self):
        run = self.runs["shortcut"]
        self.assertTrue(run["metrics"]["Task Completion"]["passed"])
        self.assertFalse(run["verified"])
        self.assertFalse(run["metrics"]["Plan Quality"]["passed"])
        self.assertEqual(run["metrics"]["Plan Adherence"]["score"], 0)
        self.assertEqual(run["metrics"]["Tool Correctness"]["score"], 0)

    def test_tool_choice_is_distinct_from_arguments(self):
        wrong = self.runs["wrong-city"]["metrics"]
        self.assertTrue(wrong["Tool Correctness"]["passed"])
        self.assertEqual(wrong["Argument Correctness"]["score"], 0)
        self.assertFalse(wrong["Task Completion"]["passed"])
        missing = self.runs["wrong-tool"]["metrics"]
        self.assertAlmostEqual(missing["Tool Correctness"]["score"], 2/3)
        self.assertFalse(missing["Tool Correctness"]["passed"])

    def test_all_three_native_simulations_stop_early(self):
        for case in SCENARIOS:
            with self.subTest(scenario=case.name):
                run = evaluate_conversation(case)
                self.assertEqual([text for role, text in run["turns"] if role == "user"],
                                 list(case.messages))
                self.assertLess(len(run["turns"]), 16)
                self.assertEqual(set(run["metrics"]),
                                 {"Conversation Completeness", "Turn Relevancy"})
                for result in run["metrics"].values():
                    self.assertTrue(result["reason"])
                    self.assertEqual(result["score"], 1)


if __name__ == "__main__":
    unittest.main()
