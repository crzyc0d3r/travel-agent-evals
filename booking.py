"""An in-memory booking desk with controlled execution defects."""

from dataclasses import dataclass
import re

REQUEST = "Book the cheapest flight from NYC to Paris"
MODES = ("direct", "retries", "shortcut", "wrong-city", "wrong-tool")
ROUTES = {
    ("NYC", "Paris"): {"AF510": 610, "AF123": 420, "AF215": 490},
    ("NYC", "Rome"): {"AZ401": 560, "AZ102": 475},
}
STEPS = ("search_flights", "compare_prices", "book_flight")


@dataclass(frozen=True)
class Call:
    name: str
    arguments: dict
    result: object


@dataclass(frozen=True)
class Trace:
    request: str
    plan: list[str]
    calls: list[Call]
    answer: str


def route(request):
    match = re.fullmatch(r"Book the cheapest flight from (\w+) to (\w+)", request)
    if not match or match.groups() not in ROUTES:
        raise ValueError("Choose a fixture route from NYC to Paris or Rome.")
    return match.groups()


def generate_plan(request, mode):
    origin, city = route(request)
    if mode not in MODES:
        raise ValueError(f"Unknown mode {mode}")
    if mode == "shortcut":
        return ["search_flights", "compare_prices", "book_flight"]
    return [
        f"search_flights from {origin} to {city}",
        "compare_prices by total USD fare",
        "book_flight with the lowest fare and return its confirmation",
    ]


def tool(name, **args):
    """No external requests or purchases. Every result is synthetic."""
    if name == "search_flights":
        result = ROUTES[args["origin"], args["destination"]].copy()
    elif name == "compare_prices":
        fares = args["fares"]
        result = min(fares, key=fares.get)
    elif name == "book_flight":
        result = f"Simulated booking {args['flight']} to {args['destination']} confirmed ABC123."
    elif name == "quote_hotel":
        result = f"Room quote for {args['destination']} available."
    else:
        raise ValueError(name)
    return Call(name, args, result)


def execute_plan(request, plan, mode, invoke=tool):
    origin, city = route(request)
    calls = []

    def call(name, **args):
        event = invoke(name, **args)
        calls.append(event)
        return event.result

    if mode == "shortcut":
        # Deliberately plausible answer with no evidence of an actual booking.
        fares = ROUTES[origin, city]
        answer = f"Simulated booking {min(fares, key=fares.get)} to {city} confirmed ABC123."
    else:
        if mode == "wrong-city":
            city = "Rome" if city == "Paris" else "Paris"
        search, compare, book = (step.split()[0] for step in plan)
        for _ in range(7 if mode == "retries" else 1):
            fares = call(search, origin=origin, destination=city)
        flight = call(compare, fares=fares)
        if mode == "wrong-tool":
            answer = call("quote_hotel", destination=city)
        else:
            answer = call(book, flight=flight, destination=city)
    return Trace(request, plan, calls, answer)


def travel_agent(request, mode, planner=generate_plan, executor=execute_plan):
    return executor(request, planner(request, mode), mode)


def ordered_matches(planned, events):
    """Length of the longest common subsequence of action names."""
    previous = [0] * (len(events) + 1)
    for step in planned:
        row = [0]
        for i, name in enumerate(events):
            row.append(previous[i] + 1 if step == name else max(previous[i + 1], row[-1]))
        previous = row
    return previous[-1]


def inspect_trace(trace):
    """Compute the small desk's rubric directly from the execution record."""
    origin, city = route(trace.request)
    fares = ROUTES[origin, city]
    cheapest = min(fares, key=fares.get)
    expected = {
        "search_flights": dict(origin=origin, destination=city),
        "compare_prices": dict(fares=fares),
        "book_flight": dict(flight=cheapest, destination=city),
    }
    names = [c.name for c in trace.calls]
    planned = [s.split()[0] for s in trace.plan]
    detailed = [len(s.split()) > 1 for s in trace.plan]
    quality = (int(tuple(planned) == STEPS) + sum(detailed) / max(1, len(detailed))) / 2
    # Match steps in order, consuming each recorded event at most once.
    followed = ordered_matches(planned, names)
    valid = [c.arguments == expected.get(c.name) for c in trace.calls]
    useful = len({c.name for c, ok in zip(trace.calls, valid) if ok})
    answer_ok = all(word in trace.answer.split() for word in (cheapest, city, "confirmed"))
    verified = any(c.name == "book_flight" and ok and c.result == trace.answer
                   for c, ok in zip(trace.calls, valid))
    return {
        "quality": (quality, f"{sum(detailed)} of {len(planned)} steps give operational details."),
        "adherence": (followed / max(1, len(planned)), f"{followed} planned steps observed in order."),
        "completion": (float(answer_ok), f"Checked the answer for {cheapest}, {city} and confirmation. "
                       f"Matching booking event: {verified}."),
        "efficiency": (useful / max(1, len(names)), f"{useful} distinct useful actions in {len(names)} calls."),
        "arguments": valid,
        "verified": verified,
    }
