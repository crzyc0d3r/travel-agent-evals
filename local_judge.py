"""Schema adapter for reproducible, fixture-specific checks without a provider."""

from deepeval.models import DeepEvalBaseLLM

from booking import inspect_trace
from conversations import complete, relevant


def verdict(ok, reason):
    return {"verdict": "yes" if ok else "no", "reason": reason}


class FixtureJudge(DeepEvalBaseLLM):
    """Answer DeepEval's structured requests from recorded events, without NLP."""

    def __init__(self, *, trace=None, case=None, history=None):
        self.trace = trace
        self.case = case
        self.history = history if history is not None else []
        super().__init__("fixture-rules")

    def load_model(self):
        return None

    def get_model_name(self):
        return "fixture-rules"

    async def a_generate(self, prompt, schema):
        return self.generate(prompt, schema)

    def generate(self, prompt, schema):
        if self.trace is not None:
            fields = self.booking_verdict(schema.__name__)
        else:
            fields = self.conversation_verdict(schema.__name__, prompt)
        return schema(**fields)

    def booking_verdict(self, kind):
        run = self.trace
        facts = inspect_trace(run)
        if kind == "Task":
            return dict(task=run.request)
        if kind == "AgentPlan":
            return dict(plan=run.plan)
        if kind == "TaskAndOutcome":
            return dict(task=run.request, outcome=run.answer)
        if kind == "TaskCompletionVerdict":
            score, reason = facts["completion"]
            return dict(verdict=score, reason=reason)
        if kind == "Verdicts":
            return dict(verdicts=[
                verdict(ok, f"{call.name} {'matches' if ok else 'conflicts with'} the requested trip.")
                for call, ok in zip(run.calls, facts["arguments"])
            ])
        if kind == "ArgumentCorrectnessScoreReason":
            flags = facts["arguments"]
            return dict(reason=f"{sum(flags)} of {len(flags)} argument sets match the route and fares.")
        key = {"PlanQualityScore": "quality", "PlanAdherenceScore": "adherence",
               "EfficiencyVerdict": "efficiency"}[kind]
        score, reason = facts[key]
        return dict(score=score, reason=reason)

    def conversation_verdict(self, kind, prompt):
        history, case = self.history, self.case
        done = complete(case, history)
        reason = f"Outcome {'met' if done else 'missing'}. {case.outcome}"
        if kind == "SimulatedInput":
            index = len(history) // 2
            if index >= len(case.messages):
                raise ValueError(f"Script ended before {case.name} was resolved")
            return dict(simulated_input=case.messages[index])
        if kind == "ConversationCompletion":
            return dict(is_complete=done, reason=reason)
        if kind == "UserIntentions":
            return dict(intentions=[case.outcome])
        if kind == "ConversationCompletenessVerdict":
            return verdict(done, reason)
        if kind == "ConversationCompletenessScoreReason":
            return dict(reason=reason)
        pairs = [(q, a) for (_, q), (_, a) in zip(history[::2], history[1::2])]
        if kind == "TurnRelevancyVerdict":
            # Use the last assistant response in this metric's sliding window.
            q, a = next((q, a) for q, a in reversed(pairs) if a in prompt)
            return verdict(relevant(q, a), f"Checked topic and booking reference for {q}")
        if kind == "TurnRelevancyScoreReason":
            count = sum(relevant(q, a) for q, a in pairs)
            return dict(reason=f"{count} of {len(pairs)} replies match the latest request.")
        raise ValueError(f"Unexpected schema {kind}")
