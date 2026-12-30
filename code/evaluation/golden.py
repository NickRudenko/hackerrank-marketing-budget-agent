"""Field-by-field comparison of generated sample plans against dataset/sample_output.csv."""
from __future__ import annotations

import csv
import json
import re


def _alloc(rows):
    return sorted((a["ad_variant_id"], a["scope"]["scope_id"], round(float(a["allocation_usd"]), 2)) for a in rows)


def _close(a, b):
    if isinstance(a, bool) or isinstance(b, bool) or a is None or b is None:
        return a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(a - b) < 0.006
    return a == b


def _ts(s):
    return re.findall(r"\d{1,2}:\d{2}", s or "")


def golden_compare(rows: list[dict], golden_path) -> dict:
    with open(golden_path, newline="", encoding="utf-8") as fh:
        exp = {r["case_id"]: r for r in csv.DictReader(fh)}
    tally = {k: [0, 0] for k in ("allocations", "unallocated", "metric_fields", "analyzed_comparison_ids",
                                 "proposed_test_present", "test_fits_budget", "test_estimated_cost",
                                 "creative_rec_present", "creative_timestamp", "evidence_recall")}
    per_case = {}
    for r in rows:
        e = exp.get(r["case_id"])
        if not e:
            continue
        c = {}

        def bump(k, ok):
            tally[k][1] += 1
            tally[k][0] += int(bool(ok))
            c[k] = bool(ok)
        bump("allocations", _alloc(json.loads(r["allocations_json"])) == _alloc(json.loads(e["allocations_json"])))
        bump("unallocated", abs(float(r["unallocated_budget_usd"]) - float(e["unallocated_budget_usd"])) < 0.01)
        got_m = {(m["ad_variant_id"], m["scope"]["scope_id"]): m for m in json.loads(r["decision_metrics_json"])}
        for m in json.loads(e["decision_metrics_json"]):
            g = got_m.get((m["ad_variant_id"], m["scope"]["scope_id"]))
            for part in ("primary", "secondary"):
                for f in ("value", "status", "meets_limit"):
                    if f in m[part]:
                        tally["metric_fields"][1] += 1
                        tally["metric_fields"][0] += int(g is not None and _close(g[part].get(f), m[part][f]))
        ec, gc = json.loads(e["comparisons_json"]), json.loads(r["comparisons_json"])
        for x in [x for x in ec if x.get("status") == "analyzed"]:
            bump("analyzed_comparison_ids", any(y.get("comparison_id") == x["comparison_id"] for y in gc))
        eprop = [x for x in ec if x.get("status") == "proposed"]
        gprop = [x for x in gc if x.get("status") == "proposed"]
        if eprop:
            bump("proposed_test_present", bool(gprop))
            if "fits_budget" in eprop[0]:
                bump("test_fits_budget", bool(gprop) and gprop[0].get("fits_budget") == eprop[0]["fits_budget"])
            if "estimated_cost_usd" in eprop[0]:
                bump("test_estimated_cost", bool(gprop) and _close(gprop[0].get("estimated_cost_usd"), eprop[0]["estimated_cost_usd"]))
        er, gr = json.loads(e["creative_recommendations_json"]), json.loads(r["creative_recommendations_json"])
        if er:
            bump("creative_rec_present", bool(gr))
            ets = {t for x in er for t in _ts(x.get("reference"))}
            if ets:
                gts = {t for x in gr for t in _ts(x.get("reference"))}
                bump("creative_timestamp", bool(ets & gts))
        eids = {x["source_id"] for x in json.loads(e["evidence_refs_json"])}
        gids = {x["source_id"] for x in json.loads(r["evidence_refs_json"])}
        tally["evidence_recall"][1] += len(eids)
        tally["evidence_recall"][0] += len(eids & gids)
        per_case[r["case_id"]] = c
    return {"summary": {k: tuple(v) for k, v in tally.items()}, "per_case": per_case}
