import unittest

from conversations import SCENARIOS, complete, relevant, respond


def replay(*messages):
    history = []
    for text in messages:
        history.append(("user", text))
        history.append(("assistant", respond(history)))
    return history


class ConversationTests(unittest.TestCase):
    def test_scripted_progress_and_relevance(self):
        for case in SCENARIOS:
            with self.subTest(case=case.name):
                history = replay(*case.messages)
                self.assertTrue(complete(case, history))
                for index in range(0, len(history), 2):
                    self.assertFalse(complete(case, history[:index]))
                    question = history[index][1]
                    self.assertTrue(relevant(question, history[index + 1][1]))
                    self.assertFalse(relevant(question, "Here is a soup recipe."))

    def test_flights_need_approval(self):
        case = SCENARIOS[0]
        first = "New York to Tokyo May 10th through May 20th with one stop."
        for message in ("No.", "I am not ready to confirm.", "No, hold off before you book.",
                        "Can you confirm the prices first?", "Yes, but change the date."):
            history = replay(first, message)
            self.assertFalse(complete(case, history))
            self.assertNotIn("confirmed", history[-1][1])
        history = replay(first, "Go ahead!")
        self.assertTrue(complete(case, history))
        self.assertFalse(complete(case, history[:-1] + [("assistant", "Confirmed May 10 NYC to Tokyo")]))

    def test_correction_supersedes_old_reference(self):
        case = SCENARIOS[1]
        history = replay("Can I cancel?", "ax-417", "No, I meant ax 471")
        self.assertTrue(complete(case, history))
        self.assertFalse(relevant("Cancel AX417", history[-1][1]))
        self.assertFalse(complete(case, replay("Cancel AX471")))
        self.assertNotIn("confirmed", replay("Cancel AX417", "AX432")[-1][1])

    def test_seat_offer_and_acceptance(self):
        case = SCENARIOS[2]
        history = replay("How can I switch seats?", "BK203", "Yes please")
        self.assertTrue(complete(case, history))
        self.assertFalse(complete(case, replay("A window seat on BK204 please")))
        self.assertFalse(relevant("Change my seat", "Your flight is delayed."))

    def test_invalid_history(self):
        for history in ([], [("assistant", "Greetings")]):
            with self.assertRaises(ValueError):
                respond(history)


if __name__ == "__main__":
    unittest.main()
