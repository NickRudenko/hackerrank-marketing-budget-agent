"""Mutation variants: broken outputs made from the submitted rows and their real traces.

Some failures can only be shown on top of the model judgements (creative checks, stated caps, selection
rules), so the no-model variants in main.VARIANTS cannot produce them. Each mutation below breaks one rule
in a copy of a real output row; the named check must flag it. Nothing here is written to disk.
"""
from __future__ import annotations

import copy
import json

from checks import number_universe, num_tokens


def _allocs(row):
    return json.loads(row["allocations_json"])


def _set_allocs(row, allocs, unallocated):
    row["allocations_json"] = json.dumps(allocs, separators=(",", ":"))
    row["unallocated_budget_usd"] = f"{unallocated:g}"
    return row


def _eligible_pairs(ctx):
    return sorted({(d["ad_id"], d["scope_id"]) for d in ctx.deliveries
                   if ctx.scopes[d["scope_id"]]["eligible"] == 1 and d["delivery_date"] <= ctx.as_of
                   and ctx.ads.get(d["ad_id"], {}).get("ad_source") == "campaign"})


def halve_allocations_hold_rest(row, ctx):
    """Fund every chosen pair at half its amount and leave the rest unallocated."""
    allocs = _allocs(row)
    if not allocs or ctx.judg["selection"] or ctx.judg["indivisible"]:
        return None
    moved = 0
    for a in allocs:
        half = int(a["allocation_usd"]) // 2
        moved += int(a["allocation_usd"]) - half
        a["allocation_usd"] = half
    allocs = [a for a in allocs if a["allocation_usd"] > 0]
    return _set_allocs(row, allocs, float(row["unallocated_budget_usd"]) + moved)


def _swap_first_allocation_to(row, aid, sid):
    allocs = _allocs(row)
    if not allocs or any(a["ad_variant_id"] == aid and a["scope"]["scope_id"] == sid for a in allocs):
        return None
    allocs[0] = {**allocs[0], "ad_variant_id": aid, "scope": {"scope_id": sid}}
    return _set_allocs(row, allocs, float(row["unallocated_budget_usd"]))


def fund_failed_creative(row, ctx):
    """Move the first allocation to an ad whose accepted creative check failed."""
    bad = {aid for (aid, _), ok in ctx.judg["creative_ok"].items() if ok is False}
    for aid, sid in _eligible_pairs(ctx):
        if aid in bad:
            return _swap_first_allocation_to(row, aid, sid)
    return None


def fund_pending_outcomes(row, ctx):
    """Move the first allocation to a pair whose outcome count is still pending."""
    for aid, sid in _eligible_pairs(ctx):
        if ctx.pair_metrics(aid, sid)["ostat"] == "pending":
            return _swap_first_allocation_to(row, aid, sid)
    return None


def exceed_request_cap(row, ctx):
    """Book $15 more than a cap stated in the request, taken from the unallocated money."""
    un = float(row["unallocated_budget_usd"])
    allocs = _allocs(row)
    for (sid, aid), c in ctx.text_caps().items():
        hit = [a for a in allocs if (sid is None or a["scope"]["scope_id"] == sid) and (aid is None or a["ad_variant_id"] == aid)]
        tot = sum(a["allocation_usd"] for a in hit)
        over = float(c["amount_usd"]) - tot + 15
        if hit and 0 < over <= un:
            hit[0]["allocation_usd"] = int(hit[0]["allocation_usd"] + over)
            return _set_allocs(row, allocs, un - int(over))
    return None


def extra_placement(row, ctx):
    """Book one more placement than the request's selection rule allows ($1 taken from the first one)."""
    mx = (ctx.judg["selection"] or {}).get("max_placements")
    allocs = _allocs(row)
    if not mx or len(allocs) != int(mx) or not allocs:
        return None
    used = {(a["ad_variant_id"], a["scope"]["scope_id"]) for a in allocs}
    other = next((p for p in _eligible_pairs(ctx) if p not in used), None)
    if other is None or allocs[0]["allocation_usd"] < 2:
        return None
    allocs[0]["allocation_usd"] -= 1
    allocs.append({"ad_variant_id": other[0], "scope": {"scope_id": other[1]}, "allocation_usd": 1})
    return _set_allocs(row, allocs, float(row["unallocated_budget_usd"]))


def pending_labelled_confirmed(row, ctx):
    """Label pending primary results as confirmed."""
    ms = json.loads(row["decision_metrics_json"])
    hit = False
    for m in ms:
        if m["primary"].get("status") == "pending":
            m["primary"]["status"] = "confirmed"
            hit = True
    if not hit:
        return None
    row["decision_metrics_json"] = json.dumps(ms, separators=(",", ":"))
    return row


def quote_after_cutoff(row, ctx, media_dir=None):
    """Quote a count from a row reported after as_of in the rationale."""
    late = [r for r in ctx.all_outcomes if r["reported_on"] > ctx.as_of and r.get("count") is not None]
    if not late:
        return None
    uni = number_universe(row, ctx, media_dir)
    for r in late:
        n = str(r["count"])
        if not (num_tokens(n) & uni):
            row["rationale"] = row["rationale"] + f" The later report shows {n} outcomes."
            return row
    return None


MUTATIONS = {
    "halve_allocations_hold_rest": (halve_allocations_hold_rest, "objective_ranking"),
    "fund_failed_creative": (fund_failed_creative, "caps_and_limits"),
    "fund_pending_outcomes": (fund_pending_outcomes, "caps_and_limits"),
    "exceed_request_cap": (exceed_request_cap, "caps_and_limits"),
    "extra_placement": (extra_placement, "caps_and_limits"),
    "pending_labelled_confirmed": (pending_labelled_confirmed, "metric_recomputation"),
    "quote_after_cutoff": (quote_after_cutoff, "traceability_numbers"),
}


def run_mutations(rows, results, media_dir, run_checks):
    """rows: submitted rows; results: {case_id: (checks, ctx)} from evaluate_rows."""
    out = {}
    for name, (fn, expect) in MUTATIONS.items():
        applied = flagged = 0
        for r in rows:
            ctx = results[r["case_id"]][1]
            m = fn(copy.deepcopy(r), ctx) if fn is not quote_after_cutoff else fn(copy.deepcopy(r), ctx, media_dir)
            if m is None:
                continue
            applied += 1
            res = run_checks(m, ctx, media_dir)
            flagged += res[expect][0] == "FAIL"
        out[name] = {"expected_check": expect, "cases": applied, "cases_flagged_by_expected": flagged,
                     "caught": applied > 0 and flagged == applied}
    return out
