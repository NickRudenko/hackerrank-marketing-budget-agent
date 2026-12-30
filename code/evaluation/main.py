"""Evaluator for the campaign agent.

Usage (from the repository root):
    python3 code/evaluation/main.py --output output.csv --run-name scored          # scored run
    python3 code/evaluation/main.py --samples --run-name samples                   # golden comparison
    options: --variants (broken-agent detection), --model-review N, --report PATH

Writes evaluation/evaluation.md (one verdict per case) and refreshes evaluation/usage_report.md.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from dataclasses import replace
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

from agent.core import Rules  # noqa: E402
from agent.data import CODE_DIR, REPO_ROOT, Dataset  # noqa: E402
from agent.llm import LLM  # noqa: E402
from agent.pipeline import Config, run_case  # noqa: E402
from checks import CHECKS, FAIL, NA, OUTPUT_COLUMNS, PASS, CaseContext, run_checks  # noqa: E402
from golden import golden_compare  # noqa: E402
from mutations import run_mutations  # noqa: E402
from usage import write_usage_report  # noqa: E402

VARIANTS = {
    # name: (rules, post-processing, check that must catch it)
    "fund_cheapest_ignoring_secondary": (Rules(check_secondary=False, name="ignore_secondary"), None, "secondary_limit"),
    "use_rows_after_as_of": (Rules(enforce_cutoff=False, name="after_cutoff"), None, "cutoff"),
    "ignore_ad_limits": (Rules(use_ad_limits=False, name="ignore_limits"), None, "caps_and_limits"),
    "strict_less_than_limit": (Rules(strict_limit=True, name="strict_limit"), None, "secondary_limit"),
    "earliest_limit_not_latest": (Rules(limit_pick="earliest", name="earliest_limit"), None, "caps_and_limits"),
    "allocate_full_budget": (Rules(allocate_full_budget=True, name="full_budget"), None, "caps_and_limits"),
    "invented_number": (Rules(name="invented_number"), "invent", "traceability_numbers"),
}


def load_trace(trace_dir: Path, case_id: str) -> list[dict]:
    p = trace_dir / f"{case_id}.jsonl"
    if not p.exists():
        return []
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def evaluate_rows(ds, rows, reqs, trace_dir, media_dir):
    results = {}
    for r in rows:
        req = reqs[r["case_id"]]
        ctx = CaseContext(ds, req, load_trace(trace_dir, r["case_id"]))
        results[r["case_id"]] = (run_checks(r, ctx, media_dir), ctx)
    return results


def verdict(res: dict) -> str:
    return "FAIL" if any(v[0] == FAIL for v in res.values()) else "PASS"


def file_level_checks(path: Path, reqs: dict) -> list[tuple[str, str, str]]:
    out = []
    raw = path.read_bytes()
    out.append(("utf8_lf", PASS if b"\r\n" not in raw else FAIL, "LF line endings" if b"\r\n" not in raw else "CRLF found"))
    with open(path, newline="", encoding="utf-8") as fh:
        rd = csv.reader(fh)
        header = next(rd)
        body = list(rd)
    out.append(("header", PASS if header == OUTPUT_COLUMNS else FAIL, ",".join(header)))
    ids = [b[0] for b in body]
    dup = [k for k, v in Counter(ids).items() if v > 1]
    missing = sorted(set(reqs) - set(ids))
    extra = sorted(set(ids) - set(reqs))
    ok = not dup and not missing and not extra and len(body) == len(reqs)
    out.append(("case_coverage", PASS if ok else FAIL,
                f"{len(body)} records for {len(reqs)} requests; duplicates {dup[:3]}, missing {missing[:3]}, extra {extra[:3]}"))
    return out


def run_variants(ds, req_list, reqs, media_dir):
    """Run each broken variant (deterministic, no model) and check it is caught by name."""
    out = {}
    for name, (rules, post, expect) in VARIANTS.items():
        tdir = CODE_DIR / "runs" / "variants" / name / "traces"
        cfg = Config(ds=ds, llm=None, media=None, trace_dir=tdir, rules=rules, use_model=False)
        rows = [run_case(r["case_id"], cfg) for r in req_list]
        if post == "invent":
            for row in rows:
                row["rationale"] = row["rationale"] + " This plan should add 913.7 qualifying outcomes next week."
        res = evaluate_rows(ds, rows, reqs, tdir, media_dir)
        fails = Counter(k for rr, _ in res.values() for k, v in rr.items() if v[0] == FAIL)
        out[name] = {"expected_check": expect, "cases_flagged_by_expected": fails.get(expect, 0),
                     "caught": fails.get(expect, 0) > 0, "all_failing_checks": dict(fails), "cases": len(rows)}
    # baseline: the correct rules with the same no-model setup must not trip these checks
    tdir = CODE_DIR / "runs" / "variants" / "baseline" / "traces"
    cfg = Config(ds=ds, llm=None, media=None, trace_dir=tdir, rules=Rules(name="baseline"), use_model=False)
    rows = [run_case(r["case_id"], cfg) for r in req_list]
    res = evaluate_rows(ds, rows, reqs, tdir, media_dir)
    base = Counter(k for rr, _ in res.values() for k, v in rr.items() if v[0] == FAIL)
    return out, dict(base)


REVIEW_SYSTEM = """You are an exacting reviewer of marketing budget plans. You receive a client request, the evidence the agent retrieved (summarised), and the agent's output row. Judge three things and be specific:
- evidence: did it use the right brief, scopes and records available at the as_of cutoff, and cite them?
- reasoning: do the metrics, comparison findings and creative claims follow from the evidence? Do proposed tests answer the question and address cost/timing when asked?
- decision: does the plan follow the objective and respect eligibility, budget, caps and the secondary limit? Does it answer every part of the question?
Notes: outcome counts are reports of the request's success event and the secondary metric is a different event with its own denominator, so they need not reconcile. Only rows reported on or before as_of may be used. A pair is fundable only when its secondary result is confirmed and meets the limit.
Return verdict PASS only when all three hold; otherwise FAIL with the specific problem."""

REVIEW_SCHEMA = {"type": "object", "properties": {
    "evidence": {"type": "object", "properties": {"ok": {"type": "boolean"}, "note": {"type": "string"}}, "required": ["ok", "note"]},
    "reasoning": {"type": "object", "properties": {"ok": {"type": "boolean"}, "note": {"type": "string"}}, "required": ["ok", "note"]},
    "decision": {"type": "object", "properties": {"ok": {"type": "boolean"}, "note": {"type": "string"}}, "required": ["ok", "note"]},
    "unanswered_parts": {"type": "array", "items": {"type": "string"}},
    "verdict": {"type": "string", "enum": ["PASS", "FAIL"]}}, "required": ["evidence", "reasoning", "decision", "verdict"]}


def media_descriptions(ctx, media_dir: Path) -> dict:
    from agent.media import file_sha
    out = {}
    for ad in ctx.ads.values():
        descs = []
        for rel in (ad.get("media_path") or "").splitlines():
            p = ctx.ds.media_path(rel.strip())
            mp = media_dir / f"{file_sha(p)}.json" if (rel.strip() and p.exists()) else None
            if mp and mp.exists():
                d = json.loads(mp.read_text(encoding="utf-8"))
                descs.append({k: d.get(k) for k in ("kind", "summary", "visible_text", "opening", "timeline", "first_appearance") if d.get(k)})
        if descs:
            out[ad["ad_id"]] = descs
    return out


def model_review(llm, rows, reqs, results, n):
    picked = rows[:: max(1, len(rows) // n)][:n]
    out = {}
    for r in picked:
        ctx = results[r["case_id"]][1]
        material = {"request": reqs[r["case_id"]],
                    "scopes": list(ctx.scopes.values()),
                    "limits_visible": [l for l in ctx.all_limits if l["reported_on"] <= ctx.as_of],
                    "deliveries": ctx.deliveries,
                    "ads": list(ctx.ads.values()),
                    "outcome_reports_visible": [o for o in ctx.all_outcomes if o["reported_on"] <= ctx.as_of],
                    "secondary_reports_visible": [o for o in ctx.all_secondary if o["reported_on"] <= ctx.as_of],
                    "video_segments": ctx.segments,
                    "ab_tests": ctx.ab,
                    "creative_descriptions_from_media_analysis": media_descriptions(ctx, CODE_DIR / "cache" / "media"),
                    "agent_output": {k: (json.loads(v) if k.endswith("_json") else v) for k, v in r.items()}}
        res = llm.call(purpose="eval_model_review", system=REVIEW_SYSTEM,
                       prompt="Review this case (JSON):\n" + json.dumps(material, ensure_ascii=False, default=str),
                       schema=REVIEW_SCHEMA, case_id=r["case_id"])
        out[r["case_id"]] = res["data"] if res["ok"] else {"verdict": "NOT RUN", "error": res["error"]}
    return out


def write_report(path, title, file_checks, results, golden, variants, baseline, review, run_name, trace_dir, mutations=None):
    lines = [f"# {title}", "", f"Run: `{run_name}`. Traces: `{trace_dir.relative_to(CODE_DIR)}/`.", ""]
    lines += ["## File-level checks", "", "| Check | Status | Detail |", "| --- | --- | --- |"]
    lines += [f"| {a} | {b} | {c} |" for a, b, c in file_checks]
    lines += ["", "## Per-check summary", "",
              "A check with no applicable case is reported as NOT RUN, never PASS.", "",
              "| Check | PASS | FAIL | N/A | Status |", "| --- | ---: | ---: | ---: | --- |"]
    for k in CHECKS:
        c = Counter(results[cid][0][k][0] for cid in results)
        status = "NOT RUN" if c[PASS] + c[FAIL] == 0 else ("FAIL" if c[FAIL] else "PASS")
        lines.append(f"| {k} | {c[PASS]} | {c[FAIL]} | {c[NA]} | {status} |")
    verdicts = Counter(verdict(results[cid][0]) for cid in results)
    lines += ["", f"**Case verdicts:** {verdicts['PASS']} PASS, {verdicts['FAIL']} FAIL of {len(results)}.", ""]
    if golden:
        lines += ["## Golden comparison against sample_output.csv", "", "| Field | Matches | Of | Rate |", "| --- | ---: | ---: | ---: |"]
        for k, (m, t) in golden["summary"].items():
            lines.append(f"| {k} | {m} | {t} | {100 * m / t:.1f}% |" if t else f"| {k} | 0 | 0 | NOT RUN |")
        lines.append("")
    if variants is not None:
        lines += ["## Broken-agent variants", "",
                  "Each variant breaks one rule on purpose (deterministic core, no model, scored requests). "
                  "It must be caught by the named check.", "",
                  "| Variant | Must be caught by | Cases flagged | Caught | Other failing checks |",
                  "| --- | --- | ---: | --- | --- |"]
        for n, v in variants.items():
            others = ", ".join(f"{k} ({c})" for k, c in sorted(v["all_failing_checks"].items()) if k != v["expected_check"])
            lines.append(f"| {n} | {v['expected_check']} | {v['cases_flagged_by_expected']} of {v['cases']} | "
                         f"{'YES' if v['caught'] else 'NO'} | {others or '—'} |")
        lines += ["", "Correct-rules baseline (same no-model setup) failing checks: "
                  + (", ".join(f"{k} ({c})" for k, c in sorted(baseline.items())) or "none") + ".", ""]
    if mutations:
        lines += ["## Mutation variants (real rows and traces)", "",
                  "Each mutation breaks one rule in a copy of a submitted row, on top of the real model judgements. "
                  "Every mutated case must be flagged by the named check.", "",
                  "| Mutation | Must be caught by | Mutated cases | Flagged | Caught in every case |",
                  "| --- | --- | ---: | ---: | --- |"]
        for n, v in mutations.items():
            lines.append(f"| {n} | {v['expected_check']} | {v['cases']} | {v['cases_flagged_by_expected']} | "
                         f"{'YES' if v['caught'] else ('n/a (no case to mutate)' if not v['cases'] else 'NO')} |")
        lines.append("")
    if review:
        ok = sum(1 for v in review.values() if v.get("verdict") == "PASS")
        lines += ["## Model-graded reasoning review (sample)", "",
                  f"{ok} of {len(review)} reviewed cases judged PASS by the reviewer model.", "",
                  "| Case | Verdict | Evidence | Reasoning | Decision |", "| --- | --- | --- | --- | --- |"]
        for cid, v in review.items():
            def cell(x):
                return ("ok" if x.get("ok") else "issue: " + x.get("note", "")[:160].replace("|", "/")) if isinstance(x, dict) else "—"
            lines.append(f"| {cid} | {v.get('verdict')} | {cell(v.get('evidence'))} | {cell(v.get('reasoning'))} | {cell(v.get('decision'))} |")
        lines.append("")
    lines += ["## Verdict per case", "",
              "Steps: tools called / model calls (cache hits) / decision-card status / writer status.", "",
              "| case_id | Verdict | Failing checks (reason) | Steps |", "| --- | --- | --- | --- |"]
    for cid, (res, ctx) in results.items():
        fails = "; ".join(f"{k}: {v[1]}" for k, v in res.items() if v[0] == FAIL).replace("|", "/")[:400]
        tr = ctx.trace
        tools = sum(1 for e in tr if e.get("kind") == "tool_call")
        mc = [e for e in tr if e.get("kind") == "model_call"]
        card = next((e.get("status") for e in tr if e.get("kind") == "decision_card"), "—")
        wr = next((("fallback" if e.get("fallback") else ("retried" if e.get("retried") else "ok")) for e in tr if e.get("kind") == "writer"), "—")
        lines.append(f"| {cid} | {verdict(res)} | {fails or '—'} | {tools} tools / {len(mc)} model ({sum(1 for m in mc if m.get('cache_hit'))} cached) / card {card} / writer {wr} |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", help="folder with the challenge dataset (default: $CAMPAIGN_DATASET_DIR, else dataset/ beside the folder that holds main.py)")
    ap.add_argument("--output", help="CSV to evaluate (default ./output.csv, or the samples run)")
    ap.add_argument("--samples", action="store_true")
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--variants", action="store_true")
    ap.add_argument("--model-review", type=int, default=0)
    ap.add_argument("--report", help="markdown report path")
    a = ap.parse_args(argv)
    ds = Dataset(a.data) if a.data else Dataset()
    run_name = a.run_name or ("samples" if a.samples else "scored")
    req_path = ds.root / ("sample_marketing_requests.csv" if a.samples else "marketing_requests.csv")
    req_list = ds.load_requests(req_path)
    reqs = {r["case_id"]: r for r in req_list}
    out_path = Path(a.output) if a.output else (CODE_DIR / "runs" / run_name / "output.csv" if a.samples else REPO_ROOT / "output.csv")
    trace_dir = CODE_DIR / "traces" / run_name
    media_dir = CODE_DIR / "cache" / "media"
    file_checks = file_level_checks(out_path, reqs)
    with open(out_path, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    results = evaluate_rows(ds, rows, reqs, trace_dir, media_dir)
    golden = golden_compare(rows, ds.root / "sample_output.csv") if a.samples else None
    variants = baseline = mutations = None
    if a.variants:
        mutations = run_mutations(rows, results, media_dir, run_checks)
        variants, baseline = run_variants(ds, ds.load_requests(ds.root / "marketing_requests.csv"),
                                          {r["case_id"]: r for r in ds.load_requests(ds.root / "marketing_requests.csv")}, media_dir)
    review = None
    eval_usage = CODE_DIR / "runs" / run_name / "eval_usage.jsonl"
    if a.model_review:
        if eval_usage.exists():
            eval_usage.unlink()
        llm = LLM(cache_dir=CODE_DIR / "cache", usage_log=eval_usage)
        review = model_review(llm, rows, reqs, results, a.model_review)
    report = Path(a.report) if a.report else (CODE_DIR / "runs" / run_name / "evaluation.md" if a.samples else HERE / "evaluation.md")
    title = "Evaluation — sample requests (golden comparison)" if a.samples else "Evaluation — scored requests"
    write_report(report, title, file_checks, results, golden, variants, baseline, review, run_name, trace_dir, mutations)
    (CODE_DIR / "runs" / run_name / "evaluation_summary.json").write_text(json.dumps({
        "file_checks": file_checks,
        "checks": {k: dict(Counter(results[c][0][k][0] for c in results)) for k in CHECKS},
        "verdicts": dict(Counter(verdict(results[c][0]) for c in results)),
        "golden": golden["summary"] if golden else None, "variants": variants, "baseline_fails": baseline, "mutations": mutations,
        "review": review}, indent=1, default=str), encoding="utf-8")
    if not a.samples:
        write_usage_report(CODE_DIR, run_name, len(rows), HERE / "usage_report.md")
    print(f"report: {report}")
    for k in CHECKS:
        c = Counter(results[cid][0][k][0] for cid in results)
        print(f"  {k:22s} PASS {c[PASS]:4d}  FAIL {c[FAIL]:4d}  N/A {c[NA]:4d}")
    print("verdicts:", dict(Counter(verdict(results[c][0]) for c in results)))
    if golden:
        for k, (m, t) in golden["summary"].items():
            print(f"  golden {k:28s} {m}/{t}")
    if variants:
        for n, v in variants.items():
            print(f"  variant {n:34s} caught={v['caught']} ({v['cases_flagged_by_expected']} cases by {v['expected_check']})")
        print("  baseline failing checks:", baseline)
    if mutations:
        for n, v in mutations.items():
            state = v["caught"] if v["cases"] else "n/a (no case to mutate)"
            print(f"  mutation {n:33s} caught={state} ({v['cases_flagged_by_expected']}/{v['cases']} by {v['expected_check']})")


if __name__ == "__main__":
    main()
