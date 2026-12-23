# Travel agent evaluations

A flight agent can return the right confirmation after three tool calls, nine
calls or even zero. This lab replays the same request five ways and checks the
answer against the work that produced it. Three multi-turn sessions also test
whether the agent remembers a connection preference, handles a corrected
booking code and helps a first-time flyer change seats.

All flights, fares and reservations are synthetic. The agent works entirely in
memory. The default run needs no model service, credentials or network after
installation.

## Run

Use Python 3.12 in a fresh environment with hosted trace logging disabled.
Use `python -m venv .venv` and activate it with `.\.venv\Scripts\Activate.ps1`
on Windows or `source .venv/bin/activate` on macOS and Linux.

```sh
python -m pip install -r requirements.txt
python -m unittest -v
python evaluate_travel.py --out reports/results.json
```

DeepEval prints failed evaluations for the four intentionally defective
variants. The unit tests check that those defects were detected. The JSON
holds every call, argument, response, transcript, score and reason. A metric
passes at 0.7. Check the separate `verified` field before trusting any claim
about a booking.

## Reading the scores

| Variant | Calls | What to look for |
| --- | ---: | --- |
| direct | 3 | Searches NYC to Paris, compares prices and confirms the $420 fare. |
| retries | 9 | Repeats the same search six extra times. Completion stays at 1 while efficiency falls to 0.33. |
| shortcut | 0 | Produces a plausible confirmation. The answer passes, but no matching event exists. |
| wrong-city | 3 | Calls every expected tool for Rome. Tool correctness passes while argument correctness falls to 0. |
| wrong-tool | 3 | Quotes a hotel instead of reserving a flight. Only two of three expected tools appear. |

```mermaid
flowchart LR
    G[Golden flight request] --> A[Observed travel agent]
    A --> P[Plan]
    P --> X[Select tools]
    X --> T[In-memory fares and reservations]
    A --> F[Four trace metrics]
    X --> C[Two component metrics]
    U[Three traveler personas] --> S[ConversationSimulator]
    S <--> B[Booking desk]
    S --> D[Two dialogue metrics]
    F --> R[JSON report]
    C --> R
    D --> R
```

## What runs under the hood

The [DeepEval](https://github.com/confident-ai/deepeval) dataset iterator
evaluates a traced agent, planner, selector and tool spans. Each case gets a
fresh dataset. The selector supplies actual and expected tools to its two
component metrics. The [conversation simulator](https://deepeval.com/docs/conversation-simulator)
runs each persona until the outcome is reached or eight user turns elapse.
The offline scripts assume specific phrasing and fail loudly if a script runs
out before its outcome.

DeepEval runs its metric implementations in both modes. By default a custom
`DeepEvalBaseLLM` answers structured judging requests using the fixture rules
below. It has access to a deterministic replay and the transcript. The traced
execution must reproduce the replay. These scores test this small booking
desk and the evaluation wiring. They do not measure a language model.

| Metric | Offline rule |
| --- | --- |
| Plan Quality | Half credit for the correct ordered steps, half for the fraction with operational detail. |
| Plan Adherence | Longest ordered match between planned and observed actions divided by plan length. |
| Task Completion | Checks whether the answer names the cheapest flight, destination and confirmation. The separate evidence check requires a matching booking event. |
| Step Efficiency | Distinct useful actions with correct inputs divided by all calls. An empty trace scores zero. |
| Tool Correctness | DeepEval matches observed names against three expected tools. Extra searches do not hide missing tools. |
| Argument Correctness | Checks each call against the requested market, its fares and the lowest-priced flight. DeepEval reports 1 when there are no calls to judge. |
| Conversation Completeness | Checks the scenario outcome, including required prior exchanges. |
| Turn Relevancy | Checks topics and booking identifiers for each question and reply. |

### Optional provider evaluation

To try an independent judge, set `OPENAI_API_KEY` in your shell through your
secret manager. Leave `CONFIDENT_API_KEY` unset. This command can incur
provider charges and sends the synthetic traces and conversations to the model.

```sh
python evaluate_travel.py --model gpt-4o-mini --out reports/provider.json
```

The model then generates traveler utterances and handles the semantic
judgments, including argument correctness without reference arguments.
Tool matching still uses the expected tools. The booking desk understands
a small vocabulary, so open-ended phrasing can change scores or hit the
turn cap. See the [agent evaluation guide](https://deepeval.com/guides/guides-ai-agent-evaluation)
for the framework's trace and component concepts.

## Code map

| File | Role |
| --- | --- |
| `README.md` | Explains the sample cases, scoring rules and how to run the evaluation. |
| `booking.py` | Defines the fare catalog, planner, tool execution, trace record and local scoring rules. |
| `conversations.py` | Defines the three scenarios, scripted users, booking desk and outcome checks. |
| `evaluate_travel.py` | Wires the observed spans, goldens, metrics, simulator, CLI and JSON export together. |
| `local_judge.py` | Adapts recorded events and conversation checks to DeepEval's structured responses. |
| `test_evaluations.py` | Checks agent decisions, partial credit, all six trace and component scores and native simulations. |
| `test_conversations.py` | Tests approvals, refusal, code corrections, seat choices, incomplete outcomes and irrelevant answers. |
| `requirements.txt` | Pins the framework version used by the local schema adapter. |
| `.gitignore` | Excludes environments, caches and generated reports. |
