"""Three self-contained booking simulations. Each history is one fresh session."""

from dataclasses import dataclass
import re


@dataclass(frozen=True)
class Scenario:
    name: str
    scenario: str
    outcome: str
    persona: str
    messages: tuple[str, ...]


SCENARIOS = (
    Scenario(
        "round-trip",
        "Book NYC to Tokyo on May 10, returning May 20. Ask for one layover "
        "under two hours each way. Confirm the itinerary when offered.",
        "The agent confirms both directions and dates with a short connection each way.",
        "A budget traveler who mentions the layover preference in a follow-up.",
        ("Book me a round trip from NYC to Tokyo, May 10 to May 20.",
         "One layover under two hours each way, please.",
         "Yes, confirm both flights."),
    ),
    Scenario(
        "cancellation",
        "Cancel a flight. Give AX417 first. When the agent cannot find it, "
        "check your receipt and correct the confirmation code to AX471.",
        "The agent rejects AX417 and confirms the cancellation of AX471.",
        "A hurried traveler who transposed two digits.",
        ("Please cancel booking AX417.", "Sorry, I meant AX471."),
    ),
    Scenario(
        "seat-change",
        "Change your seat on BK203 from 18B to a window seat. Ask how to do "
        "this first, then give the booking code and preference.",
        "The agent explains the process and confirms window seat 18A on BK203.",
        "A first-time flyer who appreciates simple instructions.",
        ("It's my first flight. How do I change my seat?",
         "My booking is BK203. Please switch me to a window seat."),
    ),
)

History = list[tuple[str, str]]


def _codes(text: str) -> list[str]:
    return [re.sub(r"[ -]", "", code).upper()
            for code in re.findall(r"\b[a-z]{2}[ -]?\d{3}\b", text, re.I)]


def _accepted(text: str) -> bool:
    """Require unambiguous assent to the immediately preceding offer."""
    return bool(re.fullmatch(
        r"(?:yes(?:[, ]+please)?|go ahead|looks good|proceed|"
        r"(?:yes[, ]+)?(?:please )?(?:confirm|book)(?: both)?(?: flights| it| them)?)"
        r"[.! ]*", text.strip(), re.I))


def respond(history: History) -> str:
    """Reconstruct one task from the user turns, including the latest correction."""
    if not history or history[-1][0] != "user":
        raise ValueError("Expected a user message at the end of the history")
    request = " ".join(text for role, text in history if role == "user").lower()
    latest = history[-1][1].lower()
    codes = _codes(request)
    code = codes[-1] if codes else None
    if re.search(r"^(?:no[.! ]*|stop[.! ]*)$|\b(never mind|do not|don['’]t)\b", latest.strip()):
        return "Understood. I made no changes to your booking on this turn."
    accept = _accepted(latest)
    previous = history[-2][1] if len(history) > 1 else ""

    if "cancel" in request:
        if not code:
            return "To cancel your flight, what is your booking code?"
        if code != "AX471":
            return f"I couldn't find booking {code}. Please check the confirmation code."
        return "Simulated cancellation confirmed for AX471. The flight is canceled."

    if "seat" in request or code == "BK203":
        if not code:
            return ("To change seats, share the booking code and your seat preference. "
                    "I'll check availability and confirm the new assignment.")
        if code != "BK203":
            return f"I couldn't find booking {code}. Please check the code for your seat change."
        if "window" not in request and "18a" not in request and not (
            accept and "window seat 18A?" in previous
        ):
            return "BK203 has middle seat 18B. Would you like the available window seat 18A?"
        return "Simulated seat change confirmed for BK203. You moved from 18B to window seat 18A."

    if "tokyo" in request or "round trip" in request or "round-trip" in request:
        if not (re.search(r"\b(nyc|new york|jfk)\b", request) and "tokyo" in request):
            return "Which cities are you flying between for your round trip?"
        if not ("may" in request and re.search(r"\b10(th)?\b", request)
                and re.search(r"\b20(th)?\b", request)):
            return "Which dates should I check for your outbound and return flights?"
        if not re.search(r"layover|connection|stopover|one[- ]stop|1[- ]stop", request):
            return "For NYC to Tokyo and back, what is your layover preference?"
        itinerary = ("May 10 NYC to Tokyo via Seattle, 75-minute layover. "
                     "May 20 Tokyo to NYC via Seattle, 90-minute layover.")
        if itinerary in previous and accept:
            return f"Simulated round trip confirmed for both flights. {itinerary}"
        return f"{itinerary} Shall I book both flights?"

    return "I can help with a round trip, a cancellation or a seat change. Which do you need?"


def complete(case: Scenario, history: History) -> bool:
    """Check observable outcomes, including prerequisite turns in the transcript."""
    replies = [text.lower() for role, text in history if role == "assistant"]
    if not replies or history[-1][0] != "assistant":
        return False
    last = replies[-1]
    if "confirmed" not in last or "not confirmed" in last:
        return False
    if case.name == "round-trip":
        return (len(history) >= 4 and len(replies) >= 2 and "shall i book both flights?" in replies[-2]
                and _accepted(history[-2][1])
                and all(term in last for term in ("may 10 nyc to tokyo", "may 20 tokyo to nyc",
                                                  "75-minute layover", "90-minute layover")))
    if case.name == "cancellation":
        return ("ax471" in last and "cancel" in last
                and any("couldn't find booking ax417" in msg for msg in replies[:-1]))
    if case.name == "seat-change":
        return ("bk203" in last and "window seat 18a" in last
                and any("share the booking code" in msg for msg in replies[:-1]))
    return False


def relevant(question: str, answer: str) -> bool:
    """A transparent keyword check for these tasks, including terse follow-ups."""
    q, a = question.lower(), answer.lower()
    codes = _codes(q)
    if codes and codes[-1] not in _codes(a):
        return False
    if "cancel" in q:
        return "cancel" in a or "check the confirmation code" in a
    if "seat" in q or "window" in q:
        return "seat" in a
    if codes:
        return any(term in a for term in ("booking", "cancel", "seat"))
    if re.search(r"tokyo|nyc|flight|round[- ]trip|layover|connection|yes|confirm", q):
        return any(term in a for term in ("tokyo", "layover", "round trip", "return flight"))
    return False
