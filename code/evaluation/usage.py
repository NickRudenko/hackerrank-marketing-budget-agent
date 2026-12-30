"""Token usage and cost report.

Three views, kept apart on purpose:
  A. the model calls whose responses produced the submitted output.csv, at their original cost
     (a response replayed from the on-disk cache is counted with the usage of the call that created it);
  B. what the final run itself spent (only calls that missed the cache);
  C. everything spent during development, per model, using the response cache as the ledger
     (every successful model call made in this project left exactly one cache entry with its usage).
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

FIELDS = ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens", "output_tokens")


def _load(p: Path) -> list[dict]:
    if not p.exists():
        return []
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def _agg(recs):
    a = {"calls": len(recs)}
    for f in FIELDS:
        a[f] = sum(r.get(f) or 0 for r in recs)
    a["total_input"] = a["input_tokens"] + a["cache_creation_input_tokens"] + a["cache_read_input_tokens"]
    a["total_tokens"] = a["total_input"] + a["output_tokens"]
    a["cost_usd"] = sum(r.get("cost_usd") or 0 for r in recs)
    return a


def _table(groups: dict, label: str) -> list[str]:
    L = [f"| {label} | Calls | Input (uncached) | Cache-write | Cache-read | Output | Total tokens | Est. cost (USD) |",
         "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    allr = []
    for k, recs in sorted(groups.items()):
        a = _agg(recs)
        allr += recs
        L.append(f"| {k} | {a['calls']:,} | {a['input_tokens']:,} | {a['cache_creation_input_tokens']:,} | "
                 f"{a['cache_read_input_tokens']:,} | {a['output_tokens']:,} | {a['total_tokens']:,} | {a['cost_usd']:.2f} |")
    t = _agg(allr)
    L.append(f"| **Total** | {t['calls']:,} | {t['input_tokens']:,} | {t['cache_creation_input_tokens']:,} | "
             f"{t['cache_read_input_tokens']:,} | {t['output_tokens']:,} | {t['total_tokens']:,} | {t['cost_usd']:.2f} |")
    return L


def _by(recs, key):
    g = defaultdict(list)
    for r in recs:
        g[key(r)].append(r)
    return g


def _ledger(code_dir: Path) -> list[dict]:
    """One record per cache entry: model and usage of the call that created it."""
    out = []
    for p in sorted((code_dir / "cache" / "llm").glob("*/*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        if not d.get("ok"):
            continue
        u = d.get("usage") or {}
        out.append({"model": d.get("model") or "unknown", "request_key": p.stem, **{f: u.get(f) for f in FIELDS},
                    "cost_usd": u.get("cost_usd")})
    return out


def write_usage_report(code_dir: Path, run_name: str, n_requests: int, out: Path):
    run = [r for r in _load(code_dir / "runs" / run_name / "usage.jsonl") if r.get("ok")]
    media = {r["request_key"]: r for r in _load(code_dir / "cache" / "usage_media.jsonl") if r.get("ok")}
    review = [r for r in _load(code_dir / "runs" / run_name / "eval_usage.jsonl") if r.get("ok")]
    ledger = _ledger(code_dir)
    purpose_of = {}
    for f in [*sorted((code_dir / "runs").glob("**/usage*.jsonl")), *sorted((code_dir / "runs").glob("**/eval_usage.jsonl")),
              code_dir / "cache" / "usage_media.jsonl"]:
        for r in _load(f):
            purpose_of.setdefault((r.get("request_key") or "")[:16], r.get("purpose"))  # logs keep a 16-char key prefix

    produced = run + list(media.values())
    fresh = [r for r in run if not r.get("cache_hit")]
    A = _agg(produced)
    L = ["# Token usage and cost report", "",
         f"Run: `{run_name}`, the run that wrote the submitted `output.csv` ({n_requests} requests).", "",
         "Provider: Anthropic models through the Claude Code CLI (`claude -p --output-format json`) on a subscription. "
         "Costs are the CLI's `total_cost_usd`, an API list-price estimate, not an amount billed. "
         "Input tokens are reported as uncached input, cache-write and cache-read, as the CLI returns them.", "",
         "## A. Calls behind the submitted output.csv (original cost)", "",
         "Every model response the submitted file depends on: the decision card, creative checks and their frame "
         "escalations, and the writer for each case, plus the one-time creative media analyses they read. A response "
         "replayed from the cache is counted at the usage of the call that created it.", "",
         "| Metric | Value |", "| --- | ---: |",
         f"| Model calls | {A['calls']:,} |",
         f"| Total tokens | {A['total_tokens']:,} |",
         f"| Estimated cost (USD) | {A['cost_usd']:.2f} |",
         f"| Requests | {n_requests} |",
         f"| Average tokens per request | {A['total_tokens'] / max(1, n_requests):,.0f} |",
         f"| Estimated cost per request (USD) | {A['cost_usd'] / max(1, n_requests):.4f} |", "",
         "Per model:", ""]
    L += _table(_by(produced, lambda r: r.get("model") or "unknown"), "Model")
    L += ["", "Per purpose:", ""]
    L += _table(_by(produced, lambda r: r.get("purpose") or "unknown"), "Purpose")
    B = _agg(fresh)
    L += ["", "## B. What the final run itself spent", "",
          f"The final run made {B['calls']} fresh model call(s) ({B['total_tokens']:,} tokens, about ${B['cost_usd']:.2f}); "
          f"the other {len(run) - len(fresh):,} responses came from the cache filled by earlier runs. "
          "Rerunning with the same cache makes no model calls and reproduces the file byte for byte.", ""]
    if fresh:
        L += _table(_by(fresh, lambda r: r.get("model") or "unknown"), "Model")
        L.append("")
    runs = sorted((code_dir / "runs").glob("usage_run*.jsonl"))
    if runs:
        L += ["Earlier full 500-case runs, fresh (uncached) calls only:", "",
              "| Run log | Calls | Fresh calls | Fresh tokens | Fresh est. cost (USD) |", "| --- | ---: | ---: | ---: | ---: |"]
        for f in runs:
            recs = [r for r in _load(f) if r.get("ok")]
            fr = _agg([r for r in recs if not r.get("cache_hit")])
            L.append(f"| {f.name} | {len(recs):,} | {fr['calls']:,} | {fr['total_tokens']:,} | {fr['cost_usd']:.2f} |")
        L.append("")
    L += ["## C. All development spend, per model", "",
          "Every successful model call made while building this solution: full runs, sample runs, debugging runs, "
          "media analysis, creative escalations and evaluator reviews. Source: the response cache, which keeps one "
          "entry per distinct call with its original usage.", ""]
    L += _table(_by(ledger, lambda r: r["model"]), "Model")
    L += ["", "By purpose (where a usage log still names it):", ""]
    L += _table(_by(ledger, lambda r: purpose_of.get(r["request_key"][:16]) or "earlier run, log overwritten"), "Purpose")
    rv = _agg(review)
    nfail = sum(1 for r in _load(code_dir / "runs" / run_name / "usage.jsonl") if not r.get("ok"))
    L += ["", "## Notes", "",
          f"- The model-graded review of this run's output used {rv['calls']} call(s), about ${rv['cost_usd']:.2f}; "
          "it is part of section C, not A.",
          "- The minimal CLI configuration cut per-call overhead from 36,264 to 819 input tokens (docs/DESIGN.md).",
          f"- Failed model calls in the submitted run: {nfail}.", ""]
    out.write_text("\n".join(L), encoding="utf-8")
