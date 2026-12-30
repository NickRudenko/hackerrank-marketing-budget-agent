# Marketing budget agent

An AI agent that decides where a marketing agency should spend its clients' remaining campaign budgets. The model interprets, the code decides.

I built it for the December 2026 edition of [HackerRank Orchestrate](https://github.com/interviewstreet/hackerrank-orchestrate-december26), a 24-hour solo hackathon, and finished #731 of 4,459.

I also wrote an article about the project: [Top 17% in a HackerRank hackathon](https://medium.com/@mykolarudenkodev/top-17-in-a-hackerrank-hackathon-e874c0039a71). It walks through one request from start to end and covers what went wrong, where I lost points and what I would do differently.

## The task

Each of the 500 requests gives a client's question, a budget, a goal (for example the lowest cost per order) and a secondary metric that must stay within a limit (for example the return rate). The agent has to pick the ads and markets to fund and the amounts, using only evidence that was available on the request's date. The evidence is spread over SQLite reports, campaign briefs, images and videos, and it contains traps: late reports, expired limits, pending audits and creatives that don't meet the booking terms.

## How it works

```
request ─► retrieval tools ─► evidence
        ─► model: decision card (structured judgements, each quoted or cited)
        ─► model: creative checks (a stronger model re-checks the unclear ones)
        ─► code: validation, metrics, limits, ranking, allocation
        ─► model: writer (prose only, every number checked)
        ─► output row + trace
```

- **Retrieval** (`code/agent/tools.py`): typed tools that enforce the date cutoff themselves and log every call.
- **Decision card** (`code/agent/decision_card.py`): the model turns free text into structured data, such as contribution values, shared caps, test prices and report rows not to trust. Each judgement must quote its source or cite a record ID. The validator rejects what it can't trace.
- **Creative checks** (`code/agent/media.py`, `code/agent/decision_card.py`): the model checks each ad against its booking terms. For video, it uses the part that actually played. Unclear cases go once to a stronger model that looks at the frames. If it is still unclear, the ad isn't funded.
- **Deterministic core** (`code/agent/core.py`): computes every metric, applies the limits, ranks the options and allocates the money.
- **Writer** (`code/agent/writer.py`): turns the finished plan into recommendations and a rationale. Numbers that aren't in its input trigger one retry; after that the text is dropped or replaced with a template.

The full rule list and design are in [docs/DESIGN.md](docs/DESIGN.md).

## How I tested it

The evaluator (`code/evaluation/`) recomputes the reference values from the raw SQL, separately from the agent's core.

| Check | Result |
| --- | --- |
| Sample requests: allocations matching the reference answers | 37 of 37 |
| Scored requests passing my own 12 checks | 500 of 500 |
| Deliberately broken agents and outputs caught | 14 of 14 |
| Model-graded review of the reasoning | 19 of 25 |

The first row compares against the organisers' sample answers. The others are my own checks, not the official score. More detail is in [docs/RESULTS.md](docs/RESULTS.md).

## Run it

You need Python 3.11 or later (standard library only) and the challenge data, which isn't included here:

```bash
git clone https://github.com/NickRudenko/hackerrank-marketing-budget-agent.git
git clone https://github.com/interviewstreet/hackerrank-orchestrate-december26.git
cp -R hackerrank-orchestrate-december26/dataset hackerrank-marketing-budget-agent/
cd hackerrank-marketing-budget-agent
```

Without any model calls:

```bash
python3 -m unittest discover -s code/tests    # unit tests
python3 code/main.py --samples --no-model     # deterministic core only
```

The full agent calls Claude through the [Claude Code](https://claude.com/claude-code) CLI, which must be installed and logged in. It also needs `ffmpeg` for the videos.

```bash
python3 code/main.py --limit 5                # a small trial, written to code/runs/scored/
python3 code/main.py                          # all 500 requests, written to output.csv
python3 code/evaluation/main.py --variants    # evaluate output.csv
```

The full run made 1,353 model calls, about $38 at list prices ([cost breakdown](docs/RESULTS.md#cost)). Responses are cached in `code/cache/`, so a rerun is free. The cache isn't published, so your wording, and sometimes a judgement, can differ from my submission.

## Project structure

```
code/
  main.py          command line entry point
  agent/           retrieval, judgement, allocation and writing
  prompts/         system prompts
  evaluation/      independent evaluator and sabotage tests
  tests/           unit tests
docs/
  DESIGN.md        responsibilities, rules and evaluator
  RESULTS.md       accuracy, review and cost
```

## Limits

- Several request sentences are parsed with regular expressions that match this dataset's wording. Other data would need new parsers or more work by the model.
- The evaluator can't always tell when a correct number is attributed to the wrong ad.
- The performance figures in the challenge data are synthetic.

## Credits

Built with Claude Code. The problem statement and dataset belong to HackerRank and are not covered by this repository's licence. The code is under the [MIT licence](LICENSE).
