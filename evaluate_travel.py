"""Run trace, component and conversation evaluations on synthetic trips."""

import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path

os.environ.update(DEEPEVAL_TELEMETRY_OPT_OUT="YES", DEEPEVAL_UPDATE_WARNING_OPT_IN="NO",
                  DEEPEVAL_DISABLE_DOTENV="1", DEEPEVAL_DISABLE_LEGACY_KEYFILE="1",
                  DEEPEVAL_FILE_SYSTEM="READ_ONLY")
if os.environ.get("CONFIDENT_API_KEY"):
    raise SystemExit("Run in a clean shell without CONFIDENT_API_KEY to keep traces local.")

from deepeval import evaluate
from deepeval.confident.api import is_confident
from deepeval.dataset import ConversationalGolden, EvaluationDataset, Golden, Persona
from deepeval.evaluate.configs import AsyncConfig, CacheConfig, DisplayConfig
from deepeval.metrics import (
    ArgumentCorrectnessMetric, ConversationCompletenessMetric, PlanAdherenceMetric,
    PlanQualityMetric, StepEfficiencyMetric, TaskCompletionMetric,
    ToolCorrectnessMetric, TurnRelevancyMetric,
)
from deepeval.test_case import LLMTestCase, ToolCall, Turn
from deepeval.tracing import observe, update_current_span, update_current_trace

import booking
from conversations import SCENARIOS, respond
from local_judge import FixtureJudge

if is_confident():
    raise SystemExit("Start a fresh local session with hosted trace logging disabled.")

THRESHOLD = 0.7


def options():
    return dict(async_config=AsyncConfig(run_async=False),
                cache_config=CacheConfig(write_cache=False),
                display_config=DisplayConfig(show_indicator=False, print_results=False,
                                             inspect_after_run=False))


def metrics_for(model, *classes):
    return [cls(threshold=THRESHOLD, model=model, async_mode=False) for cls in classes]


def scores(result, count):
    rows = {}
    for item in result.test_results:
        for metric in item.metrics_data or []:
            if metric.error or metric.score is None:
                raise ValueError(f"{metric.name} could not be scored: {metric.error}")
            rows[metric.name] = dict(score=metric.score, reason=metric.reason,
                                     passed=metric.success)
    if len(rows) != count:
        raise ValueError(f"Expected {count} distinct metrics, received {list(rows)}")
    return rows


def evaluate_booking(mode, model=None):
    # An uninstrumented execution supplies immutable input to the local judge.
    # The traced execution must reproduce the same events and result.
    reference = booking.travel_agent(booking.REQUEST, mode)
    judge = model or FixtureJudge(trace=reference)
    full = metrics_for(judge, PlanQualityMetric, PlanAdherenceMetric,
                       TaskCompletionMetric, StepEfficiencyMetric)
    component = metrics_for(judge, ToolCorrectnessMetric, ArgumentCorrectnessMetric)

    @observe(type="llm", model="rule-planner")
    def generate_plan(request, mode):
        return booking.generate_plan(request, mode)

    @observe(type="tool")
    def invoke(name, **kwargs):
        event = booking.tool(name, **kwargs)
        update_current_span(name=name, input=kwargs, output=event.result)
        return event

    @observe(type="llm", model="rule-selector", metrics=component)
    def execute_plan(request, plan, mode):
        run = booking.execute_plan(request, plan, mode, invoke)
        update_current_span(test_case=LLMTestCase(
            input=request, actual_output=run.answer,
            tools_called=[ToolCall(name=c.name, input_parameters=c.arguments, output=c.result)
                          for c in run.calls],
            expected_tools=[ToolCall(name=name) for name in booking.STEPS],
        ))
        return run

    @observe(type="agent")
    def travel_agent(request):
        run = booking.travel_agent(request, mode, generate_plan, execute_plan)
        if run != reference:
            raise RuntimeError("Tracing changed the agent execution")
        update_current_trace(input=request, output=run.answer)
        return run.answer

    data = EvaluationDataset(goldens=[Golden(input=reference.request)])
    iterator = data.evals_iterator(metrics=full, **options())
    # Keep the EvaluationResult returned by the generator on exhaustion.
    while True:
        try:
            golden = next(iterator)
        except StopIteration as end:
            result = end.value
            break
        travel_agent(golden.input)
    return dict(mode=mode, **asdict(reference),
                verified=booking.inspect_trace(reference)["verified"],
                metrics=scores(result, 6))


def evaluate_conversation(case, model=None):
    from deepeval.simulator import ConversationSimulator

    history = []
    judge = model or FixtureJudge(case=case, history=history)

    def callback(input, turns):
        history[:] = [(t.role, t.content) for t in turns]
        if not history or history[-1] != ("user", input):
            history.append(("user", input))
        answer = respond(history)
        history.append(("assistant", answer))
        return Turn(role="assistant", content=answer)

    golden = ConversationalGolden(
        scenario=case.scenario, expected_outcome=case.outcome,
        persona=Persona(characteristics=case.persona),
    )
    simulator = ConversationSimulator(model_callback=callback, simulator_model=judge,
                                      async_mode=False)
    tests = simulator.simulate(conversational_goldens=[golden], max_user_simulations=8)
    turns = [(t.role, t.content) for t in tests[0].turns]
    if turns != history:
        raise ValueError("The callback history and simulator transcript differ")
    result = evaluate(test_cases=tests, metrics=metrics_for(
        judge, ConversationCompletenessMetric, TurnRelevancyMetric), **options())
    return dict(name=case.name, outcome=case.outcome, turns=turns, metrics=scores(result, 2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", help="Opt in to a provider judge and simulated user")
    parser.add_argument("--out", type=Path, default=Path("reports/results.json"))
    args = parser.parse_args()
    if args.model and not os.getenv("OPENAI_API_KEY"):
        parser.error("Set OPENAI_API_KEY for the optional OpenAI judge.")
    report = dict(judge=args.model or "fixture-rules", threshold=THRESHOLD,
                  traces=[evaluate_booking(m, args.model) for m in booking.MODES],
                  conversations=[evaluate_conversation(c, args.model) for c in SCENARIOS])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    for row in report["traces"] + report["conversations"]:
        print(row.get("mode") or row["name"])
        for name, m in row["metrics"].items():
            print(f"  {name:28} {m['score']:.2f}  {m['reason']}")
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
