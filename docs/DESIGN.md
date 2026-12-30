# Design

The model interprets free text and media. Code makes every funding decision and computes every number. This document explains where that line sits and lists the rules the code applies.

Case, ad and scope IDs refer to the challenge dataset, which is not part of this repository.

## Who does what

| Step | Done by | Safeguard |
| --- | --- | --- |
| Retrieve evidence | Code | Tools hide rows reported after the request date and log every call |
| Read terms and conditions in free text | Model | Each judgement quotes its source or cites a record ID; untraceable items are rejected |
| Parse sentences with a fixed wording | Code | Regular expressions that keep the matched quote |
| Describe images and video frames | Model | One analysis per file, cached by file hash |
| Check a creative against its booking terms | Model | Evidence must come from the ad copy or the media description; unclear cases go once to a stronger model |
| Compute metrics, apply limits, rank, allocate | Code | Unit tests and an independent evaluator |
| Write the recommendations and rationale | Model | Numbers missing from its input trigger one retry, then removal |

If the model is unavailable, the code still produces a valid plan with template text, and the trace records the fallback.

## Rules

The first seven rules were derived from the 37 sample requests and reproduce every sample allocation. The others cover situations that appear only in the 500 scored requests.

| Rule | Behaviour |
| --- | --- |
| R1 Cutoff | Use only rows reported on or before the request date. For each delivery and event, take the latest one. |
| R2 Eligibility | Fund only eligible scopes with spend room. |
| R3 Secondary limit | Compare the rate, rounded to two decimals, with the limit. Meeting the limit exactly passes. A missing or pending rate can't be funded. |
| R4 Ranking | Lowest cost per outcome, highest net value per dollar, or most confirmed outcomes, depending on the objective. |
| R5 Allocation | Walk the ranked list. Each amount is the smallest of the scope room, the ad limit and the remaining budget. |
| R6 Ad limits | Apply the signed limit for the ad in that scope. |
| R7 Test cost | Compare the full cost of a proposed test with the money left after the rollout. |
| R8 Latest snapshot | A final reconciliation replaces an earlier open review. |
| R9 Limit in effect | The latest limit already in effect wins, not the smallest or the earliest. |
| R10 Indivisible blocks | Book the whole block or nothing. |
| R11 Creative requirements | Fund an ad only if its served creative is shown to comply. Unknown means no. |
| R12 Untrusted rows | Exclude rows whose own definition says they must not decide the plan. A pending row stays pending. |
| R13 Terms in the question | Apply contribution values, incentives and minimums only when they are quoted verbatim. |
| R14 Remaining capacity | A limit with no capacity left closes the placement. |
| R15 Worst case | When the request bounds a pending audit, test the limit against the worst possible result. |
| R16 Fixed booking options | Buy options whole and at most once, and choose the best combination that meets every limit. |
| R17 Named variant | When an approval names a creative variant, only that variant can be funded. |

Three more behaviours follow from specific wording in a request: the price of a test is read from the question, projected results are reported and ranked when the request defines a projection, and a negative creative verdict gets one re-check when it alone would leave budget unspent.

## Media

Images are read directly. Videos are sampled at one frame per second into 3×3 contact sheets, without audio. When a requirement concerns what viewers saw, only the part of the video that played is judged, based on the segment reports.

## Model runtime

The agent calls Claude through the Claude Code CLI with its own system prompt, no project context and no tools except file reading for media. This cut the overhead of a call from about 36,000 to about 800 input tokens.

Responses are cached on disk by a hash of the model, prompts, schema and input files, so reruns are free and repeatable.

## Evaluator

The evaluator recomputes the reference values from the raw SQL and doesn't use the agent's core. It takes only the model's judgements from the trace, and checks each one against its quoted source.

Its 12 checks cover the output format, budget, eligibility, caps, date cutoff, secondary limit, metrics, record IDs, numbers in the text, test cost, ranking and trace completeness. A check that applies to no case is reported as not run, never as passed.

Two kinds of sabotage test the evaluator itself:

- **Broken agents** ignore one rule on purpose, for example by using data from after the cutoff.
- **Mutated outputs** are real plans with one fault added, for example funding an ad that failed its creative check.
