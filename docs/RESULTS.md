# Results

Figures from the submitted run in December 2026. Only the final rank comes from HackerRank; everything else comes from this repository's own evaluator.

**Final rank: #731 of 4,459.**

## Accuracy on the sample requests

The organisers supplied 37 sample requests with reference answers.

| Compared with the reference | Match |
| --- | ---: |
| Allocations | 37 of 37 |
| Unallocated budget | 37 of 37 |
| Metric fields | 1,350 of 1,350 |
| Evidence references found | 750 of 752 |

## Checks on the 500 scored requests

- All 500 plans pass the evaluator's 12 checks.
- All 7 deliberately broken agents are caught.
- All 7 kinds of mutated output are caught, in every case they were applied to.

These checks show that the plans follow the rules as I understood them. They don't measure agreement with the official answers, which weren't available.

## Model review of the reasoning

A model reviewed 25 plans against the raw evidence and passed 19. In three of the six it rejected, it questioned only the written reasoning, not the evidence or the decision. The others concerned creative evidence and one disputed spending limit.

## Review before submission

Five independent AI reviewers looked for errors in a frozen baseline. Each accepted fix had to be a general rule, backed by data and covered by a test. Two proposed fixes were reverted because they made the sample results worse.

Six AI judges then compared the baseline and the revised plans on 15 cases without knowing which was which. The cases were weighted towards plans that had changed.

| Preferred plan | Votes |
| --- | ---: |
| Revised | 60 |
| Baseline | 15 |
| Tie | 15 |

## Cost

API list-price estimates reported by the CLI.

| | Model calls | Cost (USD) |
| --- | ---: | ---: |
| Responses behind the submitted plans | 1,353 | 38.22 |
| Per request, on average | 2.7 | 0.08 |
| All pipeline development, including the above | 2,434 | 85.37 |
| AI reviewers and judges | 320 | 25.27 |

Most calls used Claude Sonnet 5.5. Claude Opus 5.5 handled the unclear creative checks.
