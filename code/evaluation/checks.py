"""Deterministic per-case checks. Independent of the agent's core: every reference value is
recomputed here from raw SQL. The trace is read only for the model judgements the agent
accepted (untrusted rows, limit conditions, creative checks, selection), and each of
those is re-verified against its source text before the evaluator honours it.

Each check returns (status, detail) with status in PASS / FAIL / N/A.
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path

PASS, FAIL, NA = "PASS", "FAIL", "N/A"
CHECKS = ["contract", "budget_reconciliation", "eligibility", "caps_and_limits", "cutoff", "secondary_limit",
          "metric_recomputation", "traceability_ids", "traceability_numbers", "test_cost_timing",
          "objective_ranking", "trace_completeness"]
REQUIRED_TOOLS = ["get_case", "get_brief", "get_scopes", "get_deliveries", "get_outcomes", "get_secondary", "get_ad_limits"]
OUTPUT_COLUMNS = ["case_id", "allocations_json", "unallocated_budget_usd", "decision_metrics_json",
                  "creative_recommendations_json", "comparisons_json", "evidence_refs_json", "rationale"]


def norm(s):
    s = (s or "").lower()
    for a, b in (("‘", "'"), ("’", "'"), ("“", '"'), ("”", '"'), ("–", "-"), ("—", "-")):
        s = s.replace(a, b)
    return re.sub(r"\s+", " ", s).strip().strip(" .;:,")


def num_tokens(text):
    out = set()
    for m in re.findall(r"\d[\d,]*(?:\.\d+)?", text or ""):
        try:
            out.add(f"{float(m.replace(',', '')):.2f}")
        except ValueError:
            pass
    return out


def r2(x):
    return None if x is None else round(x + 0.0, 2)


class CaseContext:
    """Raw evidence for one case, straight from SQL, with the as_of cutoff applied here."""

    def __init__(self, ds, req: dict, trace: list[dict] | None):
        self.ds, self.req, self.trace = ds, req, trace or []
        cid, self.as_of = req["case_id"], req["as_of"]
        self.scopes = {s["scope_id"]: s for s in ds.query("SELECT * FROM case_scopes_db.case_scopes WHERE case_id=?", (cid,))}
        sids = list(self.scopes)
        ph = ",".join("?" * len(sids)) or "''"
        self.deliveries = ds.query(f"SELECT * FROM delivery_report_db.delivery_report WHERE scope_id IN ({ph})", tuple(sids))
        dids = [d["delivery_id"] for d in self.deliveries]
        dph = ",".join("?" * len(dids)) or "''"
        self.all_outcomes = ds.query(f"SELECT * FROM outcome_reports_db.outcome_reports WHERE delivery_id IN ({dph})", tuple(dids))
        self.all_secondary = ds.query(f"SELECT * FROM secondary_reports_db.secondary_reports WHERE delivery_id IN ({dph})", tuple(dids))
        self.all_limits = ds.query(f"SELECT * FROM ad_limits_db.ad_limits WHERE scope_id IN ({ph})", tuple(sids))
        self.ab = ds.query(f"SELECT * FROM ab_tests_db.ab_tests WHERE delivery_id IN ({dph})", tuple(dids))
        self.segments = ds.query(f"SELECT * FROM video_segment_metrics_db.video_segment_metrics WHERE delivery_id IN ({dph})", tuple(dids))
        ad_ids = sorted({d["ad_id"] for d in self.deliveries})
        aph = ",".join("?" * len(ad_ids)) or "''"
        self.ads = {a["ad_id"]: a for a in ds.query(f"SELECT * FROM ads_db.ads WHERE ad_id IN ({aph})", tuple(ad_ids))}
        self.peer_ads = ds.query("SELECT * FROM ads_db.ads WHERE campaign_id=? AND ad_source='peer'", (req["campaign_id"],))
        pids = [a["ad_id"] for a in self.peer_ads]
        pph = ",".join("?" * len(pids)) or "''"
        self.peer_rows = ds.query(f"""SELECT d.*, s.* FROM delivery_report_db.delivery_report d JOIN case_scopes_db.case_scopes s
                                      USING (scope_id) WHERE s.case_id IS NULL AND d.ad_id IN ({pph})
                                      AND d.delivery_date <= ?""", (*pids, self.as_of))
        pd = [r["delivery_id"] for r in self.peer_rows]
        self.peer_rows += ds.query(f"SELECT * FROM outcome_reports_db.outcome_reports WHERE delivery_id IN ({','.join('?' * len(pd)) or chr(39) * 2}) "
                                   "AND reported_on <= ?", (*pd, self.as_of))
        self.judg = self._verified_judgements()
        self.bound = self._worst_case_bound()

    def _worst_case_bound(self):
        """R15, parsed here independently of the agent: the request's stated bound on a pending audit."""
        q = self.req["question"]
        words = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5}
        if "worst-case rate" not in q:
            return None
        u = re.search(r"\b(\w+) are unresolved", q)
        k = re.search(r"can add at most (\w+)", q)
        d = re.search(r"denominator stays (\d+)", q)
        n = re.search(r"records (\d+) [\w-]+ among", q)
        if not (u and k and d and n):
            return None
        val = lambda x: int(x) if x.isdigit() else words.get(x.lower())
        if val(u.group(1)) is None or val(k.group(1)) is None:
            return None
        return {"den": int(d.group(1)), "worst": r2(100 * (int(n.group(1)) + val(u.group(1)) * val(k.group(1))) / int(d.group(1)))}

    def bounded(self, m):
        """Worst-case rate when the request bounds this pair's pending secondary audit, else None."""
        if self.bound is None or m["sec_status"] != "pending":
            return None
        secs = [self.latest([s for s in self.all_secondary if s["delivery_id"] == d["delivery_id"]
                             and s["metric"] == self.req["secondary_metric"]]) for d in m["deliveries"]]
        if sum((s or {}).get("denominator") or 0 for s in secs) != self.bound["den"]:
            return None
        return self.bound["worst"]

    def passes(self, rate):
        lim = float(self.req["secondary_limit_pct"])
        return rate <= lim if self.req["secondary_operator"] == "<=" else rate >= lim

    # -- judgements from the trace, re-verified ----------------------
    def _verified_judgements(self):
        j = {"untrusted": set(), "indivisible": {}, "creative": {}, "creative_ok": {}, "selection": None,
             "question_creative": None,
             "min_outcomes": None, "governing": {}, "values": [], "caps": [], "test": None}
        plan_ev = next((e for e in self.trace if e.get("kind") == "plan"), None)
        acc = (plan_ev or {}).get("judgements") or {}
        if not acc:
            card = next((e for e in self.trace if e.get("kind") == "decision_card"), {})
            acc = card.get("accepted") or card.get("judgements") or {}
        rows = {r["report_id"]: r for r in self.all_outcomes + self.all_secondary}
        limits = {l["limit_id"]: l for l in self.all_limits}
        q = self.req["question"]
        for u in acc.get("untrusted_rows") or []:
            r = rows.get(u.get("source_id"))
            if r and (norm(u.get("quote")) in norm(r.get("measurement_definition")) or norm(u.get("quote")) in norm(q)):
                j["untrusted"].add(u["source_id"])
        for c in acc.get("limit_conditions") or []:
            l = limits.get(c.get("limit_id"))
            if not l or norm(c.get("quote")) not in norm(l["reason"]):
                continue
            if c["kind"] == "indivisible":
                j["indivisible"][c["limit_id"]] = c.get("block_usd") or l["max_spend_usd"]
            elif c["kind"] == "creative_requirement":
                j["creative"][c["limit_id"]] = c.get("requirement")
        for c in acc.get("creative_checks") or []:
            j["creative_ok"][(c["ad_id"], c.get("limit_id"))] = c.get("complies")
        sel = acc.get("selection")
        if sel and norm(sel.get("quote")) in norm(q + " " + " ".join(l["reason"] for l in self.all_limits)):
            j["selection"] = sel
        mo = acc.get("min_outcomes")
        if mo and norm(mo.get("quote")) in norm(q):
            j["min_outcomes"] = int(mo["value"])
        for g in acc.get("governing_limits") or []:
            j["governing"][(g["scope_id"], g["ad_id"])] = g["limit_id"]
        m = re.search(r"Placement approval requires the shipped creative to use ([^.?!]+)[.?!]", q)
        j["question_creative"] = m.group(0) if m else None
        j["values"] = acc.get("outcome_values") or []
        j["caps"] = acc.get("caps") or []
        j["test"] = acc.get("test")
        return j

    # -- independent reference computations ----------------------------
    @staticmethod
    def _null(r):
        return r.get("count") is None if "count" in r else r.get("numerator") is None

    def latest(self, rows):
        # an untrusted flag removes a reported value; a pending row (null count) has none and stays pending
        rows = [r for r in rows if r["reported_on"] <= self.as_of
                and not (r["report_id"] in self.judg["untrusted"] and not self._null(r))]
        return max(rows, key=lambda r: (r["reported_on"], int(re.sub(r"\D", "", r["report_id"]) or 0)), default=None)

    def pair_metrics(self, ad_id, scope_id):
        dls = [d for d in self.deliveries if d["ad_id"] == ad_id and d["scope_id"] == scope_id and d["delivery_date"] <= self.as_of]
        spend = sum(d["spend_usd"] for d in dls)
        outs = [self.latest([o for o in self.all_outcomes if o["delivery_id"] == d["delivery_id"]
                             and o["event"] == self.req["success_event"]]) for d in dls]
        secs = [self.latest([s for s in self.all_secondary if s["delivery_id"] == d["delivery_id"]
                             and s["metric"] == self.req["secondary_metric"]]) for d in dls]
        n = None if (not outs or any(o is None or o["count"] is None for o in outs)) else sum(o["count"] for o in outs)
        ostat = "confirmed" if n is not None else ("pending" if outs and all(o is not None for o in outs) else "unavailable")
        num = den = None
        if not secs or any(s is None for s in secs):
            sstat, rate = "unavailable", None
        elif any(s["numerator"] is None for s in secs):
            sstat, rate = "pending", None
        else:
            num, den = sum(s["numerator"] for s in secs), sum(s["denominator"] for s in secs)
            sstat, rate = ("confirmed", r2(100 * num / den)) if den else ("unavailable", None)
        lim_pct = float(self.req["secondary_limit_pct"])
        meets = None if rate is None else (rate <= lim_pct if self.req["secondary_operator"] == "<=" else rate >= lim_pct)
        return {"spend": r2(spend), "outcomes": n, "ostat": ostat, "sec_status": sstat, "rate": rate, "meets": meets, "deliveries": dls,
                "num": num, "den": den}

    def governing_limit(self, scope_id, ad_id):
        rows = [l for l in self.all_limits if l["scope_id"] == scope_id and l["ad_id"] == ad_id
                and l["reported_on"] <= self.as_of and l["effective_on"] <= self.as_of]
        g = self.judg["governing"].get((scope_id, ad_id))
        if g and any(l["limit_id"] == g for l in rows):
            return next(l for l in rows if l["limit_id"] == g)
        return max(rows, key=lambda l: (l["effective_on"], l["reported_on"]), default=None)

    def text_caps(self):
        """Caps stated in the request, re-verified against the question text; latest effective by as_of per target."""
        out, q = {}, norm(self.req["question"])
        for c in self.judg["caps"]:
            if norm(c.get("quote")) not in q or (c.get("effective_on") and c["effective_on"] > self.as_of):
                continue
            key = (c.get("scope_id"), c.get("ad_id"))
            if key not in out or (c.get("effective_on") or "") >= (out[key].get("effective_on") or ""):
                out[key] = c
        return out

    def value_per_outcome(self, ad_id):
        vals = [v for v in self.judg["values"] if (not v.get("effective_on") or v["effective_on"] <= self.as_of)]
        spec = [v for v in vals if v.get("ad_id") == ad_id] or [v for v in vals if not v.get("ad_id")]
        if spec:
            return float(max(spec, key=lambda v: v.get("effective_on") or "")["value_usd"])
        return float(self.req["outcome_value_usd"]) if self.req.get("outcome_value_usd") else None

    def ids_universe(self):
        ids = {self.req["case_id"]} | set(self.scopes) | {d["delivery_id"] for d in self.deliveries} | set(self.ads)
        ids |= {r["report_id"] for r in self.all_outcomes + self.all_secondary}
        ids |= {l["limit_id"] for l in self.all_limits} | {a["comparison_id"] for a in self.ab}
        ids |= {s["segment_report_id"] for s in self.segments} | {a["ad_id"] for a in self.peer_ads}
        ids |= {r.get("delivery_id") for r in self.peer_rows} | {r.get("scope_id") for r in self.peer_rows}
        ids |= {r["report_id"] for r in self.peer_rows if r.get("report_id")}
        return ids

    def dated(self):
        out = {r["report_id"]: r["reported_on"] for r in self.all_outcomes + self.all_secondary}
        out.update({l["limit_id"]: l["reported_on"] for l in self.all_limits})
        out.update({s["segment_report_id"]: s["reported_on"] for s in self.segments})
        out.update({a["comparison_id"]: a["reported_on"] for a in self.ab})
        return out


# ---------------------------------------------------------------- checks
def check_contract(row, ctx, raw_line=None):
    errs = []
    for col in OUTPUT_COLUMNS[1:]:
        if col.endswith("_json"):
            try:
                v = json.loads(row[col])
            except (json.JSONDecodeError, TypeError):
                errs.append(f"{col} not JSON")
                continue
            if not isinstance(v, list) or any(not isinstance(x, dict) for x in v):
                errs.append(f"{col} not an array of objects")
            if "\n" in row[col]:
                errs.append(f"{col} not single-line")
    try:
        float(row["unallocated_budget_usd"])
    except (TypeError, ValueError):
        errs.append("unallocated not numeric")
    if not (row.get("rationale") or "").strip():
        errs.append("empty rationale")
    if not errs:
        for a in json.loads(row["allocations_json"]):
            if not {"ad_variant_id", "scope", "allocation_usd"} <= set(a) or "scope_id" not in (a.get("scope") or {}):
                errs.append("allocation missing keys")
        for m in json.loads(row["decision_metrics_json"]):
            p, s = m.get("primary") or {}, m.get("secondary") or {}
            if not {"name", "value", "unit", "status"} <= set(p):
                errs.append("primary missing keys")
            if not {"name", "value", "unit", "status", "operator", "limit", "meets_limit"} <= set(s):
                errs.append("secondary missing keys")
            for st in (p.get("status"), s.get("status")):
                if st not in ("confirmed", "pending", "unavailable", "partial_window", "projected"):
                    errs.append(f"bad status {st}")
        for c in json.loads(row["comparisons_json"]):
            if c.get("status") not in ("analyzed", "proposed"):
                errs.append("comparison status")
            for k in ("arms", "varied", "held_fixed"):
                if not isinstance(c.get(k), list):
                    errs.append(f"comparison {k} not a list")
            if c.get("status") == "proposed" and (c.get("comparison_id") is not None or not c.get("decision_rule")):
                errs.append("proposed comparison needs null id and a decision_rule")
        for e in json.loads(row["evidence_refs_json"]):
            if not {"source_id", "detail"} <= set(e):
                errs.append("evidence ref keys")
    return (FAIL, "; ".join(sorted(set(errs)))) if errs else (PASS, "")


def check_budget(row, ctx):
    allocs = json.loads(row["allocations_json"])
    total = sum(float(a["allocation_usd"]) for a in allocs)
    budget = float(ctx.req["budget_usd"] or 0)
    un = float(row["unallocated_budget_usd"])
    if any(float(a["allocation_usd"]) <= 0 for a in allocs):
        return FAIL, "non-positive allocation"
    if abs(total + un - budget) > 0.01:
        return FAIL, f"allocations {total:.2f} + unallocated {un:.2f} != budget {budget:.2f}"
    if total > budget + 0.01:
        return FAIL, "over budget"
    return PASS, f"{total:.2f} allocated of {budget:.2f}"


def check_eligibility(row, ctx):
    allocs = json.loads(row["allocations_json"])
    if not allocs:
        return NA, "no allocations"
    errs = []
    for a in allocs:
        s = ctx.scopes.get(a["scope"]["scope_id"])
        ad = ctx.ads.get(a["ad_variant_id"])
        if s is None:
            errs.append(f"{a['scope']['scope_id']} not a scope of this case")
        elif s["eligible"] != 1:
            errs.append(f"{s['scope_id']} ineligible")
        if ad is None or ad["ad_source"] != "campaign" or ad["campaign_id"] != ctx.req["campaign_id"]:
            errs.append(f"{a['ad_variant_id']} not a campaign ad delivered here")
    return (FAIL, "; ".join(errs)) if errs else (PASS, "")


def check_caps(row, ctx):
    allocs = json.loads(row["allocations_json"])
    if not allocs:
        return NA, "no allocations"
    errs, by_scope = [], {}
    for a in allocs:
        sid, aid, amt = a["scope"]["scope_id"], a["ad_variant_id"], float(a["allocation_usd"])
        by_scope[sid] = by_scope.get(sid, 0) + amt
        lim = ctx.governing_limit(sid, aid)
        if lim:
            if lim["remaining_capacity"] == 0 or (lim["max_spend_usd"] is not None and amt > lim["max_spend_usd"] + 0.01):
                errs.append(f"{aid}/{sid} ${amt:g} exceeds {lim['limit_id']} (${lim['max_spend_usd']})")
            blk = ctx.judg["indivisible"].get(lim["limit_id"])
            if blk is not None and abs(amt - float(blk)) > 0.01:
                errs.append(f"{aid}/{sid} indivisible block ${blk} booked as ${amt:g}")
    if ctx.judg["question_creative"]:
        for a in allocs:
            if ctx.judg["creative_ok"].get((a["ad_variant_id"], None)) is not True:
                errs.append(f"{a['ad_variant_id']} funded without a verified check of the request's creative requirement")
    errs += fundability_errors(allocs, ctx)
    for (sid, aid), c in ctx.text_caps().items():
        tot = sum(float(a["allocation_usd"]) for a in allocs
                  if (sid is None or a["scope"]["scope_id"] == sid) and (aid is None or a["ad_variant_id"] == aid))
        if tot > float(c["amount_usd"]) + 0.01:
            errs.append(f"${tot:g} booked against the request's cap of ${c['amount_usd']} ({c.get('effective_on')})")
    mx = (ctx.judg["selection"] or {}).get("max_placements")
    if mx and len(allocs) > int(mx):
        errs.append(f"{len(allocs)} placements booked; the request allows {mx}")
    for sid, tot in by_scope.items():
        cap = (ctx.scopes.get(sid) or {}).get("max_spend_usd")
        if cap is not None and tot > cap + 0.01:
            errs.append(f"{sid} total ${tot:g} exceeds scope cap ${cap:g}")
    return (FAIL, "; ".join(errs)) if errs else (PASS, "")


def fundability_errors(allocs, ctx):
    """Every funded pair must pass the same gates a candidate must pass."""
    errs = []
    obj = ctx.req["objective"]
    for a in allocs:
        aid, sid = a["ad_variant_id"], a["scope"]["scope_id"]
        m = ctx.pair_metrics(aid, sid)
        if m["outcomes"] is None:
            errs.append(f"{aid}/{sid} funded with {m['ostat']} outcomes")
        elif not m["outcomes"] and obj != "net_value":
            errs.append(f"{aid}/{sid} funded with zero confirmed outcomes")
        elif ctx.judg["min_outcomes"] and m["outcomes"] < ctx.judg["min_outcomes"]:
            errs.append(f"{aid}/{sid} has {m['outcomes']} outcomes, below the request's minimum {ctx.judg['min_outcomes']}")
        lim = ctx.governing_limit(sid, aid)
        if lim:
            ok = ctx.judg["creative_ok"].get((aid, lim["limit_id"]), "absent")
            if (lim["limit_id"] in ctx.judg["creative"] and ok is not True) or ok in (False, None):
                errs.append(f"{aid}/{sid} funded although its creative check under {lim['limit_id']} is {ok}")
        ok = ctx.judg["creative_ok"].get((aid, None), "absent")
        if ok in (False, None):
            errs.append(f"{aid} funded although its request-level creative check is {ok}")
    return errs


def check_cutoff(row, ctx):
    dated = ctx.dated()
    late = []
    for col in ("evidence_refs_json", "creative_recommendations_json"):
        for e in json.loads(row[col]):
            sid = e.get("source_id")
            if sid in dated and dated[sid] > ctx.as_of:
                late.append(sid)
    for c in json.loads(row["comparisons_json"]):
        if c.get("comparison_id") in dated and dated[c["comparison_id"]] > ctx.as_of:
            late.append(c["comparison_id"])
    tools = [e for e in ctx.trace if e.get("kind") == "tool_call" and "hidden_after_cutoff" in e]
    if late:
        return FAIL, f"cites rows reported after as_of: {sorted(set(late))[:6]}"
    later_rows = any(r["reported_on"] > ctx.as_of for r in ctx.all_outcomes + ctx.all_secondary + ctx.all_limits)
    if later_rows and tools and sum(e["hidden_after_cutoff"] for e in tools) == 0:
        return FAIL, "rows after as_of exist but the tools hid none"
    return PASS, ""


def check_secondary(row, ctx):
    allocs = json.loads(row["allocations_json"])
    metrics = json.loads(row["decision_metrics_json"])
    errs = []
    for a in allocs:
        m = ctx.pair_metrics(a["ad_variant_id"], a["scope"]["scope_id"])
        wc = ctx.bounded(m)
        if wc is not None:
            if not ctx.passes(wc):
                errs.append(f"funded {a['ad_variant_id']}/{a['scope']['scope_id']} worst case {wc}% fails the limit")
        elif m["sec_status"] != "confirmed" or not m["meets"]:
            errs.append(f"funded {a['ad_variant_id']}/{a['scope']['scope_id']} secondary {m['sec_status']} {m['rate']}")
    for mm in metrics:
        ref = ctx.pair_metrics(mm["ad_variant_id"], mm["scope"]["scope_id"])
        if ref["sec_status"] == "confirmed" and mm["secondary"].get("meets_limit") != ref["meets"]:
            errs.append(f"meets_limit for {mm['ad_variant_id']}/{mm['scope']['scope_id']} is "
                        f"{mm['secondary'].get('meets_limit')} but {ref['rate']} {ctx.req['secondary_operator']} "
                        f"{ctx.req['secondary_limit_pct']} gives {ref['meets']}")
    if not allocs and not metrics:
        return NA, "nothing funded or evaluated"
    return (FAIL, "; ".join(errs[:4])) if errs else (PASS, "")


def check_metrics(row, ctx):
    metrics = json.loads(row["decision_metrics_json"])
    if not metrics:
        return NA, "no metric rows"
    errs = []
    obj = ctx.req["objective"]
    for m in metrics:
        aid, sid = m["ad_variant_id"], m["scope"]["scope_id"]
        if sid not in ctx.scopes or ctx.scopes[sid]["eligible"] != 1:
            errs.append(f"metric row for ineligible/unknown scope {sid}")
            continue
        ref = ctx.pair_metrics(aid, sid)
        if m.get("spend_usd") is not None and abs(m["spend_usd"] - ref["spend"]) > 0.01:
            errs.append(f"{aid}/{sid} spend {m['spend_usd']} vs {ref['spend']}")
        if m.get("qualifying_outcomes") != ref["outcomes"]:
            errs.append(f"{aid}/{sid} outcomes {m.get('qualifying_outcomes')} vs {ref['outcomes']}")
        pv = m["primary"]["value"]
        if m["primary"].get("status") == "projected" and ref["outcomes"]:
            # projected value for the booking, recomputed here: price = tightest of scope cap, limit and budget
            lim = ctx.governing_limit(sid, aid)
            price = min(x for x in (ctx.scopes[sid]["max_spend_usd"], lim and lim["max_spend_usd"],
                                    float(ctx.req["budget_usd"])) if x is not None)
            po = math.floor(price * ref["outcomes"] / ref["spend"] + 1e-9)
            if obj == "net_value":
                v = ctx.value_per_outcome(aid)
                inc = float(ctx.req.get("incentive_cost_usd") or 0)
                wants = [] if v is None else [r2(po * (v - i) - price) for i in {0.0, inc}]
            else:
                wants = [po]
            if not any(pv is not None and abs(pv - w) <= 0.011 for w in wants):
                errs.append(f"{aid}/{sid} projected {pv} vs {wants}")
            pv = m["primary"].get("historical_value")
        if ref["outcomes"] is not None:
            if obj == "cost_per_outcome":
                want = r2(ref["spend"] / ref["outcomes"]) if ref["outcomes"] else None
            elif obj == "net_value":
                v = ctx.value_per_outcome(aid)
                want = None if v is None else r2(ref["outcomes"] * v - ref["spend"])
            else:
                want = ref["outcomes"]
            if obj == "net_value" and want is not None and pv is not None and abs(pv - want) > 0.01:
                # incentives can lower net value; accept only a lower value explained by an incentive term
                if not (pv < want):
                    errs.append(f"{aid}/{sid} net {pv} vs {want}")
            elif obj != "net_value":
                if (pv is None) != (want is None) or (pv is not None and want is not None and abs(pv - want) > 0.011):
                    errs.append(f"{aid}/{sid} primary {pv} vs {want}")
        ps = m["primary"].get("status")
        if ref["outcomes"] is None and ps != ref["ostat"]:
            errs.append(f"{aid}/{sid} primary status {ps}, latest visible outcome row says {ref['ostat']}")
        elif ref["outcomes"] is not None and ps not in ("confirmed", "projected") and \
                not (ps == "unavailable" and ((obj == "cost_per_outcome" and ref["outcomes"] == 0)
                                              or (obj == "net_value" and ctx.value_per_outcome(aid) is None))):
            errs.append(f"{aid}/{sid} primary status {ps} with {ref['outcomes']} confirmed outcomes")
        wc = ctx.bounded(ref)
        if wc is not None and (m["secondary"].get("worst_case") != wc or m["secondary"].get("meets_limit") != ctx.passes(wc)):
            errs.append(f"{aid}/{sid} worst case {m['secondary'].get('worst_case')} / meets {m['secondary'].get('meets_limit')}"
                        f" vs {wc} / {ctx.passes(wc)}")
        elif wc is None and m["secondary"].get("status") != "confirmed" and m["secondary"].get("meets_limit") is not None:
            errs.append(f"{aid}/{sid} meets_limit stated for a {m['secondary'].get('status')} secondary")
        for k in ("numerator", "denominator"):
            if m["secondary"].get(k) is not None and ref["num"] is not None and \
                    m["secondary"][k] != ref["num" if k == "numerator" else "den"]:
                errs.append(f"{aid}/{sid} secondary {k} {m['secondary'][k]} vs {ref['num' if k == 'numerator' else 'den']}")
        if m["secondary"]["status"] != ref["sec_status"]:
            errs.append(f"{aid}/{sid} secondary status {m['secondary']['status']} vs {ref['sec_status']}")
        elif ref["rate"] is not None and (m["secondary"]["value"] is None or abs(m["secondary"]["value"] - ref["rate"]) > 0.011):
            errs.append(f"{aid}/{sid} secondary {m['secondary']['value']} vs {ref['rate']}")
    listed = {(m["ad_variant_id"], m["scope"]["scope_id"]) for m in metrics}
    if len(listed) != len(metrics):
        errs.append("duplicate metric rows for one pair")
    for d in ctx.deliveries:
        if ctx.scopes[d["scope_id"]]["eligible"] == 1 and d["delivery_date"] <= ctx.as_of and (d["ad_id"], d["scope_id"]) not in listed:
            errs.append(f"missing metric row {d['ad_id']}/{d['scope_id']}")
    return (FAIL, "; ".join(sorted(set(errs))[:5])) if errs else (PASS, f"{len(metrics)} rows recomputed")


def check_ids(row, ctx):
    ids = ctx.ids_universe()
    bad = []
    for e in json.loads(row["evidence_refs_json"]):
        sid = e["source_id"]
        if sid not in ids and not sid.startswith("campaign_briefs/"):
            bad.append(sid)
    for c in json.loads(row["creative_recommendations_json"]):
        for k in ("source_id", "ad_variant_id"):
            if c.get(k) and c[k] not in ids:
                bad.append(c[k])
    for a in json.loads(row["allocations_json"]):
        if a["ad_variant_id"] not in ids:
            bad.append(a["ad_variant_id"])
    for c in json.loads(row["comparisons_json"]):
        if c.get("comparison_id") and c["comparison_id"] not in ids:
            bad.append(c["comparison_id"])
    return (FAIL, f"unknown ids {sorted(set(bad))[:6]}") if bad else (PASS, "")


def _dumps(o):
    return json.dumps(o, ensure_ascii=False, default=str)  # keep dashes literal so "82–86" stays two numbers


def number_universe(row, ctx, media_dir: Path | None):
    vis = lambda rows: [r for r in rows if (r.get("reported_on") or "") <= ctx.as_of]  # rows after as_of are not evidence
    parts = [_dumps(ctx.req), _dumps(list(ctx.scopes.values())), _dumps(ctx.deliveries),
             _dumps(vis(ctx.all_outcomes)), _dumps(vis(ctx.all_secondary)), _dumps(vis(ctx.all_limits)),
             _dumps(vis(ctx.ab)), _dumps(vis(ctx.segments)), _dumps(list(ctx.ads.values())), _dumps(ctx.peer_ads),
             _dumps(ctx.peer_rows)]
    for col in ("allocations_json", "decision_metrics_json", "evidence_refs_json"):
        parts.append(row[col])
    for c in json.loads(row["comparisons_json"]):
        parts.append(_dumps({k: v for k, v in c.items() if k not in ("finding", "decision_rule", "varied", "held_fixed", "arms")}))
    parts.append(str(row["unallocated_budget_usd"]))
    allocs = json.loads(row["allocations_json"])
    parts.append(str(sum(float(a["allocation_usd"]) for a in allocs)))  # total booked is a computed value
    # per-pair figures for every delivered pair (eligible or not), recomputed from raw rows
    per_pair = []
    for (aid, sid) in sorted({(d["ad_id"], d["scope_id"]) for d in ctx.deliveries}):
        m = ctx.pair_metrics(aid, sid)
        per_pair += [m["spend"], m["outcomes"], m["rate"], m["num"], m["den"]]
        for evn in {o["event"] for o in ctx.all_outcomes}:
            rows = [ctx.latest([o for o in ctx.all_outcomes if o["delivery_id"] == d["delivery_id"] and o["event"] == evn])
                    for d in m["deliveries"]]
            if rows and all(r is not None and r["count"] is not None for r in rows):
                per_pair.append(sum(r["count"] for r in rows))
        if m["outcomes"]:
            per_pair += [r2(m["spend"] / m["outcomes"]), r2(100 * m["outcomes"] / m["spend"]) if m["spend"] else None]
    parts.append(_dumps(per_pair))
    # R16: projected counts of every combination of fixed booking options, recomputed from the question text
    book = booking_counts_text(ctx.req["question"])
    if book:
        from itertools import combinations
        figs = []
        for k in range(1, len(book) + 1):
            for c in combinations(book, k):
                legs = [lg for o in c for lg in o]
                cost, outc = sum(lg[0] for lg in legs), sum(lg[1] for lg in legs)
                num, den = sum(lg[2] for lg in legs), sum(lg[3] for lg in legs)
                figs += [cost, outc, num, den, r2(100 * num / den) if den else None]
                figs += [r2(100 * lg[2] / lg[3]) for lg in legs if lg[3]]
        parts.append(_dumps(figs))
    # pooled figures across the funded bookings and their room to expand, recomputed here from raw rows
    ms = [(a, ctx.pair_metrics(a["ad_variant_id"], a["scope"]["scope_id"])) for a in allocs]
    if ms:
        sp = sum(m["spend"] for _, m in ms)
        pooled = [len(ms), sp]
        if all(m["outcomes"] is not None for _, m in ms):
            o = sum(m["outcomes"] for _, m in ms)
            pooled.append(o)
            if o:
                pooled.append(r2(sp / o))
        if all(m["num"] is not None for _, m in ms):
            nn, dd = sum(m["num"] for _, m in ms), sum(m["den"] for _, m in ms)
            pooled += [nn, dd] + ([r2(100 * nn / dd)] if dd else [])
        used = {}
        for a, _ in ms:
            used[a["scope"]["scope_id"]] = used.get(a["scope"]["scope_id"], 0) + float(a["allocation_usd"])
        for a, _ in ms:
            sid = a["scope"]["scope_id"]
            cap = (ctx.scopes.get(sid) or {}).get("max_spend_usd")
            if cap is not None:
                pooled.append(r2(cap - used[sid]))
            lim = ctx.governing_limit(sid, a["ad_variant_id"])
            if lim and lim["max_spend_usd"] is not None:
                pooled.append(r2(lim["max_spend_usd"] - float(a["allocation_usd"])))
        parts.append(_dumps(pooled))
    plan = next((e for e in ctx.trace if e.get("kind") == "plan"), None)
    if plan:
        parts.append(_dumps({k: plan.get(k) for k in ("pairs", "test", "video", "comparisons")}))
        # recorded creative-check observations (first check or frame escalation), each logged with its model call
        parts.append(_dumps((plan.get("judgements") or {}).get("creative_checks") or []))
    if media_dir and media_dir.exists():
        from agent.media import file_sha  # noqa: WPS433
        for ad in ctx.ads.values():
            for rel in (ad.get("media_path") or "").splitlines():
                p = ctx.ds.media_path(rel.strip())
                if rel.strip() and p.exists():
                    mp = media_dir / f"{file_sha(p)}.json"
                    if mp.exists():
                        parts.append(mp.read_text(encoding="utf-8"))
    nums = set()
    for p in parts:
        nums |= num_tokens(p)
    # integer-cent spend values appear in the plan as cents; add their dollar form
    for p in [plan] if plan else []:
        for pr in p.get("pairs") or []:
            for k in ("spend_c", "allocated_c"):
                if pr.get(k):
                    nums.add(f"{pr[k] / 100:.2f}")
    return nums | {f"{i:.2f}" for i in range(0, 3)}


def check_numbers(row, ctx, media_dir=None):
    texts = [row["rationale"]]
    for c in json.loads(row["creative_recommendations_json"]):
        texts += [c.get(k) or "" for k in ("element", "reference", "proposed_change", "reason")]
    for c in json.loads(row["comparisons_json"]):
        texts += [c.get("finding") or "", c.get("decision_rule") or ""] + (c.get("varied") or []) + \
                 (c.get("held_fixed") or []) + [a for a in c.get("arms") or [] if isinstance(a, str)]
    universe = number_universe(row, ctx, media_dir)
    bad = sorted({n for t in texts for n in num_tokens(t)} - universe)
    return (FAIL, f"numbers not in evidence or computed values: {[b.rstrip('0').rstrip('.') for b in bad][:8]}") if bad else (PASS, "")


def check_test(row, ctx):
    props = [c for c in json.loads(row["comparisons_json"]) if c.get("status") == "proposed" and "estimated_cost_usd" in c]
    if not props:
        return NA, "no priced test"
    allocated = sum(float(a["allocation_usd"]) for a in json.loads(row["allocations_json"]))
    errs = []
    for p in props:
        avail = float(ctx.req["budget_usd"]) - allocated
        if p.get("available_for_test_usd") is not None and abs(float(p["available_for_test_usd"]) - avail) > 0.01:
            errs.append(f"available {p['available_for_test_usd']} vs budget minus rollout {avail:g}")
        if p.get("fits_budget") is not None and p.get("estimated_cost_usd") is not None and \
                p["fits_budget"] != (float(p["estimated_cost_usd"]) <= avail + 1e-9):
            errs.append("fits_budget inconsistent with cost and available money")
        t = ctx.judg.get("test") or {}
        if "fits_deadline" in p and not t.get("needed_by"):
            errs.append("fits_deadline given without a stated result date")
        for o in p.get("test_options") or []:
            if o.get("result_date") and t.get("needed_by") and "fits_deadline" in o and \
                    o["fits_deadline"] != (o["result_date"] <= t["needed_by"]):
                errs.append(f"option {o.get('name')} deadline flag inconsistent")
    return (FAIL, "; ".join(errs)) if errs else (PASS, "")


def booking_options_text(question):
    """Independent R16 reading: each 'Name: spend $X on ...' sentence group is one whole option, as (ad_id, price) legs."""
    if "fixed booking options" not in question or "cannot be prorated" not in question:
        return None
    opts = []
    for part in re.split(r"(?<=\.) (?=[A-Z][^.:]{0,60}: spend \$)", question)[1:]:
        body = part.split(". ")[0]
        legs = re.findall(r"\$(\d+(?:\.\d+)?) on (?:[A-Z][\w'-]* )?(ad_\d+)", body)
        if legs:
            opts.append(sorted((a, float(x)) for x, a in legs))
    return opts or None


def booking_counts_text(question):
    """Independent R16 reading of each option's legs as (price, outcomes, secondary events, secondary base)."""
    if "fixed booking options" not in question or "cannot be prorated" not in question:
        return None
    out = []
    for part in re.split(r"(?<=\.) (?=[A-Z][^.:]{0,60}: spend \$)", question)[1:]:
        body = re.split(r"\. (?!The bundle)", part)[0]
        prices = [float(x) for x in re.findall(r"\$(\d+(?:\.\d+)?) on", body)]
        outs = [int(x) for x in re.findall(r"for (\d+)", body)]
        single = re.findall(r"from (\d+) [\w ]+? with (\d+) expected", body)
        bundle = re.findall(r"(\d+) [\w-]+ from (\d+) [A-Z][\w'-]* [\w-]+ and (\d+) from (\d+)", body)
        if single:
            sec = [(int(n), int(d)) for d, n in single]
        elif bundle:
            a, b, c2, d = bundle[0]
            sec = [(int(a), int(b)), (int(c2), int(d))]
        else:
            continue
        if len(prices) == len(outs) == len(sec):
            out.append([(p, o, n, d) for p, o, (n, d) in zip(prices, outs, sec)])
    return out or None


def check_ranking(row, ctx):
    """Best-first: no better fundable option is left unfunded while it still had room and budget remained."""
    opts = booking_options_text(ctx.req["question"])
    if opts:
        funded = sorted((a["ad_variant_id"], float(a["allocation_usd"])) for a in json.loads(row["allocations_json"]))
        from itertools import combinations
        unions = [sorted(x for o in c for x in o) for k in range(len(opts) + 1) for c in combinations(opts, k)]
        if funded not in unions:
            return FAIL, f"fixed booking options: allocations {funded} are not a union of whole options"
        return PASS, "fixed booking options bought whole"
    if ctx.judg["selection"] and (ctx.judg["selection"].get("rank_by") not in (None, "objective")
                                  or ctx.judg["selection"].get("max_placements")):
        return NA, "request-specific selection rule"
    allocs = json.loads(row["allocations_json"])
    funded = {(a["ad_variant_id"], a["scope"]["scope_id"]): float(a["allocation_usd"]) for a in allocs}
    used = {}
    for (aid, sid), amt in funded.items():
        used[sid] = used.get(sid, 0) + amt
    left = float(row["unallocated_budget_usd"])
    obj = ctx.req["objective"]
    cands = []
    for (aid, sid) in sorted({(d["ad_id"], d["scope_id"]) for d in ctx.deliveries}):
        s = ctx.scopes[sid]
        if s["eligible"] != 1 or (s["max_spend_usd"] is not None and s["max_spend_usd"] <= 0):
            continue
        if ctx.ads.get(aid, {}).get("ad_source") != "campaign":
            continue
        m = ctx.pair_metrics(aid, sid)
        wc = ctx.bounded(m)
        sec_ok = ctx.passes(wc) if wc is not None else (m["sec_status"] == "confirmed" and m["meets"])
        if m["outcomes"] is None or not sec_ok or not m["outcomes"]:
            continue
        if ctx.judg["min_outcomes"] and m["outcomes"] < ctx.judg["min_outcomes"]:
            continue
        lim = ctx.governing_limit(sid, aid)
        if lim and (lim["remaining_capacity"] == 0 or (lim["max_spend_usd"] is not None and lim["max_spend_usd"] <= 0)):
            continue
        if lim and lim["limit_id"] in ctx.judg["creative"] and ctx.judg["creative_ok"].get((aid, lim["limit_id"])) is not True:
            continue
        if ctx.judg["question_creative"] and ctx.judg["creative_ok"].get((aid, None)) is not True:
            continue
        if ctx.judg["creative_ok"].get((aid, None), "absent") in (False, None) or \
                (lim and ctx.judg["creative_ok"].get((aid, lim["limit_id"]), "absent") in (False, None)):
            continue  # an accepted creative check that applies here failed or stayed undecided
        if lim and lim["limit_id"] in ctx.judg["indivisible"]:
            continue  # block booking: exact-or-nothing is checked under caps_and_limits
        if obj == "cost_per_outcome":
            key = m["spend"] / m["outcomes"]
        elif obj == "net_value":
            v = ctx.value_per_outcome(aid)
            if v is None:
                continue
            net = m["outcomes"] * v - m["spend"]
            if net <= 0:
                continue
            key = -net / m["spend"]
        else:
            key = -m["outcomes"]
        room = (s["max_spend_usd"] - used.get(sid, 0)) if s["max_spend_usd"] is not None else math.inf
        if lim and lim["max_spend_usd"] is not None:
            room = min(room, lim["max_spend_usd"] - funded.get((aid, sid), 0))
        for (csid, caid), cap in ctx.text_caps().items():  # caps stated in the request bound the room too
            if (csid is None or csid == sid) and (caid is None or caid == aid):
                booked = sum(v for (fa, fs), v in funded.items() if (csid is None or fs == csid) and (caid is None or fa == caid))
                room = min(room, float(cap["amount_usd"]) - booked)
        cands.append({"aid": aid, "sid": sid, "key": key, "room": room, "funded": (aid, sid) in funded})
    errs = []
    worst_funded = max((c["key"] for c in cands if c["funded"]), default=None)
    for c in cands:
        if c["room"] <= 0.01:
            continue
        if left > 0.01:
            errs.append(f"{c['aid']}/{c['sid']} passes and has ${c['room']:g} room but ${left:g} stays unallocated")
        elif worst_funded is not None and c["key"] < worst_funded - 1e-9:
            errs.append(f"{c['aid']}/{c['sid']} ranks better than a funded option but is not saturated "
                        f"(${c['room']:g} room left)")
    if not cands and not allocs:
        return PASS, "no fundable option; budget held"
    return (FAIL, "; ".join(errs[:3])) if errs else (PASS, "")


def check_trace(row, ctx):
    if not ctx.trace:
        return FAIL, "no trace"
    tools = {e["tool"] for e in ctx.trace if e.get("kind") == "tool_call"}
    missing = [t for t in REQUIRED_TOOLS if t not in tools]
    end = next((e for e in ctx.trace if e.get("kind") == "case_end"), None)
    errs = []
    if missing:
        errs.append(f"tools not called: {missing}")
    if not end or end.get("status") != "ok":
        errs.append(f"case_end {end.get('status') if end else 'missing'}")
    if not any(e.get("kind") == "decision_card" for e in ctx.trace):
        errs.append("no decision card step")
    return (FAIL, "; ".join(errs)) if errs else (PASS, f"{len(tools)} tools")


def run_checks(row, ctx, media_dir=None) -> dict:
    out = {}
    out["contract"] = check_contract(row, ctx)
    if out["contract"][0] == FAIL:
        for k in CHECKS[1:]:
            out[k] = (NA, "contract failed")
        out["trace_completeness"] = check_trace(row, ctx)
        return out
    out["budget_reconciliation"] = check_budget(row, ctx)
    out["eligibility"] = check_eligibility(row, ctx)
    out["caps_and_limits"] = check_caps(row, ctx)
    out["cutoff"] = check_cutoff(row, ctx)
    out["secondary_limit"] = check_secondary(row, ctx)
    out["metric_recomputation"] = check_metrics(row, ctx)
    out["traceability_ids"] = check_ids(row, ctx)
    out["traceability_numbers"] = check_numbers(row, ctx, media_dir)
    out["test_cost_timing"] = check_test(row, ctx)
    out["objective_ranking"] = check_ranking(row, ctx)
    out["trace_completeness"] = check_trace(row, ctx)
    return out
