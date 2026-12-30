"""Deterministic decision core.

Input:  evidence bundle (from tools) + validated judgements (from the decision card,
        or the deterministic fallback) + Rules switches.
Output: a Plan dict with per-pair metrics, allocations, sensitivities, test feasibility,
        analysed comparisons, video segment analytics and evidence references.

All money is handled in integer cents. Rules R1-R17 are documented in docs/DESIGN.md.
The Rules switches exist so the evaluator can build deliberately broken variants.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, asdict
from datetime import date, timedelta

from .tools import Tools


# ---------------------------------------------------------------- switches
@dataclass(frozen=True)
class Rules:
    enforce_cutoff: bool = True        # R1
    check_secondary: bool = True       # R3
    strict_limit: bool = False         # R3 broken variant: treat the limit value as failing
    use_ad_limits: bool = True         # R6/R9
    limit_pick: str = "latest"         # R9: "latest" | "earliest" (broken variant)
    allocate_full_budget: bool = False  # broken variant: dump leftover budget on the top pick
    name: str = "agent"


DEFAULT_RULES = Rules()


# ---------------------------------------------------------------- helpers
def cents(x) -> int:
    return int(round(float(x) * 100))


def dollars(c: int):
    v = c / 100
    return int(v) if c % 100 == 0 else round(v, 2)


def r2(x):
    return None if x is None else round(float(x) + 0.0, 2)


def num_suffix(s: str) -> int:
    m = re.search(r"(\d+)$", s or "")
    return int(m.group(1)) if m else 0


def d(s: str) -> date:
    return date.fromisoformat(s[:10])


def fmt_ts(ms: int) -> str:
    s = int(ms) // 1000
    return f"{s // 60:02d}:{s % 60:02d}"


def nice_date(s: str) -> str:
    dt = d(s)
    return f"{dt.strftime('%b')} {dt.day}"


# ---------------------------------------------------------------- evidence
def gather_evidence(tools: Tools, case_id: str) -> dict:
    """Retrieve everything the plan can depend on, through the traced tools."""
    req = tools.get_case(case_id)
    brief = tools.get_brief(req["campaign_id"])
    scopes = tools.get_scopes(case_id)
    sids = [s["scope_id"] for s in scopes]
    deliveries = tools.get_deliveries(sids)
    dids = [x["delivery_id"] for x in deliveries]
    ab = tools.get_ab_tests(dids)
    extra = sorted({a["delivery_id"] for a in ab} - set(dids))
    all_dids = dids + extra
    outcomes = tools.get_outcomes(all_dids)
    secondary = tools.get_secondary(all_dids)
    limits = tools.get_ad_limits(sids)
    segments = tools.get_video_segments(dids)
    peers = tools.get_peer_benchmarks(req["campaign_id"])
    ad_ids = sorted({x["ad_id"] for x in deliveries})
    ads = tools.get_ads(ad_ids)
    return {"request": req, "brief": brief, "scopes": scopes, "deliveries": deliveries,
            "outcomes": outcomes, "secondary": secondary, "limits": limits, "ab_tests": ab,
            "video_segments": segments, "peers": peers, "ads": ads}


EMPTY_JUDGEMENTS = {
    "outcome_values": [], "incentives": [], "min_outcomes": None, "caps": [], "test": None,
    "untrusted_rows": [], "limit_conditions": [], "governing_limits": [], "creative_checks": [],
    "question_creative_requirement": None,  # R17 {"requirement", "quote", "source_id": "question"}
    "booking_options": None,  # R16 fixed booking options parsed from the request
    "secondary_bound": None,  # R15 {"known", "max_additional", "denominator", "quote", "source_id": "question"}
    "selection": None,  # {"max_placements": int|None, "rank_by": RANK_MODES, "quote": str}
}

# Ranking overrides the decision card may select (each must quote the question).
RANK_MODES = ("objective", "projected_outcomes", "total_outcomes", "total_net_value")


# ---------------------------------------------------------------- core
class Core:
    def __init__(self, ev: dict, judg: dict | None = None, rules: Rules = DEFAULT_RULES):
        self.ev = ev
        self.j = {**EMPTY_JUDGEMENTS, **(judg or {})}
        self.rules = rules
        self.req = ev["request"]
        self.as_of = self.req["as_of"]
        self.deadline = self.req["decision_deadline"]
        self.objective = self.req["objective"]
        self.op = self.req["secondary_operator"].strip()
        self.limit_pct = float(self.req["secondary_limit_pct"])
        self.budget_c = cents(self.req["budget_usd"] or 0)
        self.untrusted = {u["source_id"] for u in self.j["untrusted_rows"]}
        self.notes: list[str] = []

    # -- row selection (R1, R8, R12) ---------------------------------
    def _visible(self, rows):
        # an untrusted flag discards a reported value; a pending row (null count) carries none, so it stays
        rows = [r for r in rows if r["report_id"] not in self.untrusted
                or (r.get("count") is None if "count" in r else r.get("numerator") is None)]
        if self.rules.enforce_cutoff:
            rows = [r for r in rows if r["reported_on"] <= self.as_of]
        return rows

    def latest(self, rows):
        rows = self._visible(rows)
        if not rows:
            return None
        return max(rows, key=lambda r: (r["reported_on"], num_suffix(r["report_id"])))

    def outcome_row(self, delivery_id):
        ev = self.req["success_event"]
        return self.latest([o for o in self.ev["outcomes"] if o["delivery_id"] == delivery_id and o["event"] == ev])

    def secondary_row(self, delivery_id):
        m = self.req["secondary_metric"]
        return self.latest([s for s in self.ev["secondary"] if s["delivery_id"] == delivery_id and s["metric"] == m])

    # -- R3 -----------------------------------------------------------
    def meets(self, rate: float | None):
        if rate is None:
            return None
        if self.op == "<=":
            return rate < self.limit_pct if self.rules.strict_limit else rate <= self.limit_pct
        if self.op == ">=":
            return rate > self.limit_pct if self.rules.strict_limit else rate >= self.limit_pct
        raise ValueError(f"unknown operator {self.op}")

    # -- outcome value terms (R13) ------------------------------------
    def _term(self, items, ad_id):
        def ok(t):
            return not t.get("effective_on") or t["effective_on"] <= self.as_of
        specific = [t for t in items if t.get("ad_id") == ad_id and ok(t)]
        general = [t for t in items if not t.get("ad_id") and ok(t)]
        pick = specific or general
        if not pick:
            return None
        return max(pick, key=lambda t: t.get("effective_on") or "")

    def outcome_value(self, ad_id):
        t = self._term(self.j["outcome_values"], ad_id)
        if t:
            return float(t["value_usd"]), "decision_card"
        if self.req.get("outcome_value_usd"):
            return float(self.req["outcome_value_usd"]), "request"
        return None, None

    def incentive(self, ad_id):
        if self.req.get("incentive_cost_usd"):
            return float(self.req["incentive_cost_usd"]), "request"
        t = self._term(self.j["incentives"], ad_id)
        if t:
            return float(t["value_usd"]), "decision_card"
        return 0.0, None

    # -- limits (R6, R9, R10, R14) ------------------------------------
    def governing_limit(self, scope_id, ad_id):
        rows = [l for l in self.ev["limits"] if l["scope_id"] == scope_id and l["ad_id"] == ad_id]
        if self.rules.enforce_cutoff:
            rows = [l for l in rows if l["reported_on"] <= self.as_of and l["effective_on"] <= self.as_of]
        if not rows:
            return None
        for g in self.j["governing_limits"]:
            if g["scope_id"] == scope_id and g["ad_id"] == ad_id:
                hit = [l for l in rows if l["limit_id"] == g["limit_id"]]
                if hit:
                    return hit[0]
        key = lambda l: (l["effective_on"], l["reported_on"], num_suffix(l["limit_id"]))
        return min(rows, key=key) if self.rules.limit_pick == "earliest" else max(rows, key=key)

    def limit_condition(self, limit_id):
        return [c for c in self.j["limit_conditions"] if c["limit_id"] == limit_id]

    def creative_check(self, ad_id, limit_id):
        for c in self.j["creative_checks"]:
            if c["ad_id"] == ad_id and c.get("limit_id") in (limit_id, None):
                return c
        return None

    def text_caps(self):
        """Caps stated in the question text: latest effective by as_of per target."""
        out = {}
        for c in self.j["caps"]:
            if c.get("effective_on") and c["effective_on"] > self.as_of:
                continue
            key = (c.get("scope_id"), c.get("ad_id"))
            if key not in out or (c.get("effective_on") or "") >= (out[key].get("effective_on") or ""):
                out[key] = c
        return out

    # -- pairs ----------------------------------------------------------
    def build_pairs(self):
        scopes = {s["scope_id"]: s for s in self.ev["scopes"]}
        ads = {a["ad_id"]: a for a in self.ev["ads"]}
        groups: dict[tuple, list] = {}
        for dl in self.ev["deliveries"]:
            if self.rules.enforce_cutoff and dl["delivery_date"] > self.as_of:
                continue
            s = scopes[dl["scope_id"]]
            if s["eligible"] != 1:
                continue
            groups.setdefault((dl["ad_id"], dl["scope_id"]), []).append(dl)
        caps = self.text_caps()
        pairs = []
        for (ad_id, scope_id), dls in sorted(groups.items(), key=lambda kv: (kv[0][1], kv[0][0])):
            s = scopes[scope_id]
            p = {"ad_id": ad_id, "scope_id": scope_id, "region": s.get("region"),
                 "delivery_ids": [x["delivery_id"] for x in dls],
                 "delivery_dates": [x["delivery_date"] for x in dls],
                 "spend_c": sum(cents(x["spend_usd"]) for x in dls),
                 "impressions": sum(x["impressions"] for x in dls), "clicks": sum(x["clicks"] for x in dls),
                 "ad_source": ads.get(ad_id, {}).get("ad_source", "campaign")}
            # primary counts
            orows = [self.outcome_row(x["delivery_id"]) for x in dls]
            p["outcome_report_ids"] = [o["report_id"] for o in orows if o]
            if any(o is None for o in orows):
                p["outcome_status"], p["outcomes"] = "unavailable", None
            elif any(o["count"] is None for o in orows):
                p["outcome_status"], p["outcomes"] = "pending", None
                p["outcome_settles_on"] = max(o["settles_on"] or "" for o in orows) or None
            else:
                p["outcome_status"], p["outcomes"] = "confirmed", sum(o["count"] for o in orows)
            # other outcome events reported for the same deliveries (context only, never used for ranking)
            other = {}
            for evname in sorted({o["event"] for o in self.ev["outcomes"] if o["delivery_id"] in p["delivery_ids"]} - {self.req["success_event"]}):
                rows = [self.latest([o for o in self.ev["outcomes"] if o["delivery_id"] == x["delivery_id"] and o["event"] == evname]) for x in dls]
                if all(r is not None and r["count"] is not None for r in rows):
                    other[evname] = {"count": sum(r["count"] for r in rows), "report_ids": [r["report_id"] for r in rows],
                                     "definition": rows[0].get("measurement_definition")}
            p["other_events"] = other
            # secondary counts
            srows = [self.secondary_row(x["delivery_id"]) for x in dls]
            p["secondary_report_ids"] = [r["report_id"] for r in srows if r]
            p["sec_window_days"] = max((r["window_days"] for r in srows if r), default=None)
            if any(r is None for r in srows):
                p["sec_status"], p["sec_num"], p["sec_den"] = "unavailable", None, None
            elif any(r["numerator"] is None for r in srows):
                p["sec_status"], p["sec_num"] = "pending", None
                p["sec_den"] = sum(r["denominator"] or 0 for r in srows)
                p["sec_settles_on"] = max(r["settles_on"] or "" for r in srows) or None
            else:
                p["sec_num"] = sum(r["numerator"] for r in srows)
                p["sec_den"] = sum(r["denominator"] for r in srows)
                p["sec_status"] = "confirmed" if p["sec_den"] > 0 else "unavailable"
            p["sec_rate"] = r2(100 * p["sec_num"] / p["sec_den"]) if p["sec_status"] == "confirmed" else None
            p["meets_limit"] = self.meets(p["sec_rate"])
            b = self.j.get("secondary_bound")
            if b and p["sec_status"] == "pending" and p["sec_den"] == b["denominator"]:
                # R15: the request bounds the pending audit; judge the limit on its worst case
                p["sec_best_case"] = r2(100 * b["known"] / b["denominator"])
                p["sec_worst_case"] = r2(100 * (b["known"] + b["max_additional"]) / b["denominator"])
                p["meets_limit"] = self.meets(p["sec_worst_case"])
            # primary value
            n, spend = p["outcomes"], p["spend_c"] / 100
            val, val_src = self.outcome_value(ad_id)
            inc, inc_src = self.incentive(ad_id)
            p.update(value_per_outcome=val, value_source=val_src, incentive_per_outcome=inc, incentive_source=inc_src)
            p["cpo"] = r2(spend / n) if n else None
            p["net_value"] = r2(n * (val - inc) - spend) if (n is not None and val is not None) else None
            p["net_per_dollar"] = r2(p["net_value"] / spend) if (p["net_value"] is not None and spend) else None
            p["outcomes_per_100usd"] = r2(100 * n / spend) if (n is not None and spend) else None
            # scope cap (R2) and caps stated in the question
            cap_c = None if s.get("max_spend_usd") is None else cents(s["max_spend_usd"])
            for key in ((scope_id, None), (scope_id, ad_id)):
                if key in caps:
                    c = cents(caps[key]["amount_usd"])
                    cap_c = c if cap_c is None else min(cap_c, c)
            p["scope_cap_c"] = cap_c
            # ad limit (R6/R9/R14)
            lim = self.governing_limit(scope_id, ad_id) if self.rules.use_ad_limits else None
            p["limit"] = lim
            p["limit_c"] = None
            p["indivisible_c"] = None
            p["creative_requirement"] = None
            if lim:
                lc = None if lim["max_spend_usd"] is None else cents(lim["max_spend_usd"])
                if lim["remaining_capacity"] is not None:
                    if lim["remaining_capacity"] == 0:
                        lc = 0
                    elif n and spend:
                        cap_from_capacity = cents(lim["remaining_capacity"] * spend / n)
                        lc = cap_from_capacity if lc is None else min(lc, cap_from_capacity)
                p["limit_c"] = lc
                for cond in self.limit_condition(lim["limit_id"]):
                    if cond["kind"] == "indivisible":
                        p["indivisible_c"] = cents(cond.get("block_usd") or lim["max_spend_usd"] or 0)
                    elif cond["kind"] == "creative_requirement":
                        chk = self.creative_check(ad_id, lim["limit_id"])
                        p["creative_requirement"] = {"requirement": cond.get("requirement"),
                                                     "complies": None if chk is None else chk.get("complies"),
                                                     "evidence": None if chk is None else chk.get("evidence")}
                        if chk and str(chk.get("source", "")).startswith("escalation"):
                            p["creative_media_verdict"] = {"complies": chk.get("complies"), "observation": chk.get("evidence"),
                                                           "frame": chk.get("window_checked")}
            qr = self.j.get("question_creative_requirement")
            qchk = next((c for c in self.j["creative_checks"] if c["ad_id"] == ad_id and c.get("limit_id") is None), None)
            # R17: a creative requirement stated in the request applies to every candidate ad.
            # So does any accepted request-level creative check (limit_id null), whatever its wording;
            # limit-level checks stay tied to their own limit and scope.
            if qr or qchk is not None:
                chk = self.creative_check(ad_id, None) if qr else qchk
                qc = None if chk is None else chk.get("complies")
                req_text = qr["requirement"] if qr else (qchk.get("requirement") or "creative requirement stated in the request")
                prev = p["creative_requirement"]
                if prev is None:
                    p["creative_requirement"] = {"requirement": req_text, "source_id": "question",
                                                 "complies": qc, "evidence": None if chk is None else chk.get("evidence")}
                else:
                    both = [prev["complies"], qc]
                    prev["complies"] = False if False in both else (None if None in both else True)
                    prev["requirement"] = f"{prev['requirement']}; and {req_text}"
            if (None, ad_id) in caps:
                c = cents(caps[(None, ad_id)]["amount_usd"])
                p["limit_c"] = c if p["limit_c"] is None else min(p["limit_c"], c)
            pairs.append(p)
        return pairs

    # -- fundability and ranking (R2-R5) -------------------------------
    def fund_reasons(self, p) -> list[str]:
        why = []
        if p["ad_source"] != "campaign":
            why.append("peer ad")
        if p["scope_cap_c"] is not None and p["scope_cap_c"] <= 0:
            why.append("scope cap is $0")
        if p["outcome_status"] != "confirmed":
            why.append(f"primary outcome {p['outcome_status']}")
        elif self.objective == "cost_per_outcome" and not p["outcomes"]:
            why.append("zero confirmed outcomes")
        elif self.objective == "net_value" and self.projection_mode() != "total_net_value" and \
                (p["net_value"] is None or p["net_value"] <= 0):
            why.append("net value unavailable or not positive")  # projection rules gate on projected net instead
        elif self.objective == "max_confirmed_outcomes" and not p["outcomes"]:
            why.append("zero confirmed outcomes")
        if self.rules.check_secondary:
            if p["sec_status"] != "confirmed" and p.get("sec_worst_case") is not None:
                if not p["meets_limit"]:
                    why.append(f"secondary worst case {p['sec_worst_case']}% fails {self.op} {self.limit_pct:g}%")
            elif p["sec_status"] != "confirmed":
                why.append(f"secondary {p['sec_status']}")
            elif not p["meets_limit"]:
                why.append(f"secondary {p['sec_rate']}% fails {self.op} {self.limit_pct:g}%")
        mo = self.j.get("min_outcomes")
        if mo and p["outcomes"] is not None and p["outcomes"] < int(mo["value"]):
            why.append(f"fewer than {mo['value']} confirmed outcomes")
        if p["limit_c"] is not None and p["limit_c"] <= 0:
            why.append("ad limit is $0")
        cr = p["creative_requirement"]
        if cr is not None and cr["complies"] is not True:
            why.append("creative requirement " + ("not met" if cr["complies"] is False else "not verified"))
        return why

    def planned_amount_c(self, p):
        if p["indivisible_c"] is not None:
            return p["indivisible_c"]
        caps = [c for c in (p["scope_cap_c"], p["limit_c"], self.budget_c) if c is not None]
        return min(caps)

    def projection_mode(self):
        mode = (self.j.get("selection") or {}).get("rank_by")
        return mode if mode in ("projected_outcomes", "total_net_value") else None

    def projected_net(self, p):
        """Projected whole outcomes for the booking x (value - incentive) - booking price."""
        if not p["outcomes"] or not p["spend_c"] or p["value_per_outcome"] is None:
            return None
        po = math.floor(self.planned_amount_c(p) * p["outcomes"] / p["spend_c"] + 1e-9)
        return r2(po * (p["value_per_outcome"] - (p["incentive_per_outcome"] or 0)) - self.planned_amount_c(p) / 100)

    def projected_outcomes(self, p):
        if not p["outcomes"] or not p["spend_c"]:
            return None
        return math.floor(self.planned_amount_c(p) * p["outcomes"] / p["spend_c"] + 1e-9)

    def rank_key(self, p):
        sel = self.j.get("selection") or {}
        mode = sel.get("rank_by") or "objective"
        if mode == "projected_outcomes":
            return (-(p["projected_outcomes"] or 0), p["spend_c"] / p["outcomes"], p["scope_id"], p["ad_id"])
        if mode == "total_outcomes":
            return (-p["outcomes"], p["spend_c"], p["scope_id"], p["ad_id"])
        if mode == "total_net_value" and p.get("projected_net") is not None:
            return (-p["projected_net"], p["scope_id"], p["ad_id"])
        if mode == "total_net_value" and p["net_value"] is not None:
            return (-p["net_value"], p["scope_id"], p["ad_id"])
        if self.objective == "cost_per_outcome":
            return (p["spend_c"] / p["outcomes"], -p["outcomes"], p["scope_id"], p["ad_id"])
        if self.objective == "net_value":
            return (-p["net_value"] / (p["spend_c"] / 100), -p["net_value"], p["scope_id"], p["ad_id"])
        return (-p["outcomes"], p["spend_c"], p["scope_id"], p["ad_id"])

    def allocate(self, pairs):
        fundable = [p for p in pairs if not p["why_not"]]
        fundable.sort(key=self.rank_key)
        for i, p in enumerate(fundable):
            p["rank"] = i + 1
        total_cap = None
        for (sid, aid), c in self.text_caps().items():
            if sid is None and aid is None:
                total_cap = cents(c["amount_usd"])
        remaining = self.budget_c if total_cap is None else min(self.budget_c, total_cap)
        used: dict[str, int] = {}
        allocs = []
        max_n = (self.j.get("selection") or {}).get("max_placements")
        for p in fundable:
            if max_n and len(allocs) >= int(max_n):
                p["skip_reason"] = f"request allows at most {max_n} placement(s)"
                break
            room = (p["scope_cap_c"] - used.get(p["scope_id"], 0)) if p["scope_cap_c"] is not None else remaining
            amt = min(room, remaining)
            if p["limit_c"] is not None:
                amt = min(amt, p["limit_c"])
            if p["indivisible_c"] is not None:
                amt = p["indivisible_c"] if amt >= p["indivisible_c"] else 0
                if amt == 0:
                    p["skip_reason"] = "indivisible block does not fit"
            if amt <= 0:
                continue
            allocs.append({"ad_id": p["ad_id"], "scope_id": p["scope_id"], "amount_c": amt})
            p["allocated_c"] = amt
            used[p["scope_id"]] = used.get(p["scope_id"], 0) + amt
            remaining -= amt
        if self.rules.allocate_full_budget and allocs:
            left = self.budget_c - sum(a["amount_c"] for a in allocs)
            allocs[0]["amount_c"] += left
        return fundable, allocs

    # -- fixed booking options (R16) ----------------------------------
    HARD_BLOCKS = ("peer ad", "scope cap is $0", "ad limit is $0", "creative requirement")

    def allocate_booking(self, pairs, book):
        """R16: options are bought whole, at most once, overlapping options exclude each other; the combination with
        the most projected outcomes wins (then lower cost, then fewer options) among those that fit the budget, the
        scope and ad caps, the secondary limit on the combined projected counts and any per-market cap."""
        from itertools import combinations
        region_scope = {}
        for p in pairs:
            region_scope.setdefault((p["ad_id"], (p["region"] or "").lower()), p)
        opts, notes = [], []
        for o in book["options"]:
            legs, bad = [], None
            for lg in o["legs"]:
                p = region_scope.get((lg["ad_id"], lg["region"].lower()))
                amt = cents(lg["cost_usd"])
                if p is None:
                    bad = f"{lg['ad_id']} in {lg['region']} is not an eligible scope for this request"
                elif any(w.startswith(self.HARD_BLOCKS) for w in p["why_not"]):
                    bad = f"{lg['ad_id']} in {lg['region']}: " + "; ".join(p["why_not"])
                elif p["limit_c"] is not None and amt > p["limit_c"]:
                    bad = f"{lg['ad_id']} in {lg['region']}: ${lg['cost_usd']:g} exceeds the ad cap"
                legs.append({**lg, "scope_id": p and p["scope_id"], "amount_c": amt, "pair": p})
            opts.append({"name": o["name"], "legs": legs, "blocked": bad})
        total_cap = next((cents(c["amount_usd"]) for (sid, aid), c in self.text_caps().items()
                          if sid is None and aid is None), None)
        limit_c = self.budget_c if total_cap is None else min(self.budget_c, total_cap)
        best, evaluated = None, []
        usable = [o for o in opts if not o["blocked"]]
        for k in range(1, len(usable) + 1):
            for combo in combinations(usable, k):
                legs = [lg for o in combo for lg in o["legs"]]
                keys = [(lg["ad_id"], lg["scope_id"]) for lg in legs]
                if len(set(keys)) < len(keys):
                    continue  # overlapping options
                cost = sum(lg["amount_c"] for lg in legs)
                outc = sum(lg["outcomes"] for lg in legs)
                num, den = sum(lg["sec_num"] for lg in legs), sum(lg["sec_den"] for lg in legs)
                rate = r2(100 * num / den) if den else None
                why = []
                if cost > limit_c:
                    why.append("over budget")
                by_scope = {}
                for lg in legs:
                    by_scope[lg["scope_id"]] = by_scope.get(lg["scope_id"], 0) + lg["amount_c"]
                for sid, c in by_scope.items():
                    cap = next(lg["pair"]["scope_cap_c"] for lg in legs if lg["scope_id"] == sid)
                    if cap is not None and c > cap:
                        why.append(f"over the {sid} cap")
                if rate is None or not self.meets(rate):
                    why.append(f"combined secondary {rate}% fails {self.op} {self.limit_pct:g}%")
                if book.get("market_cap_pct") is not None:
                    for lg in legs:
                        mr = r2(100 * lg["sec_num"] / lg["sec_den"]) if lg["sec_den"] else None
                        if mr is None or mr > book["market_cap_pct"]:
                            why.append(f"{lg['region']} secondary {mr}% exceeds the {book['market_cap_pct']:g}% market cap")
                row = {"options": [o["name"] for o in combo], "cost_usd": dollars(cost), "projected_outcomes": outc,
                       "secondary_num": num, "secondary_den": den, "secondary_rate_pct": rate, "fails": why}
                evaluated.append(row)
                if not why:
                    key = (-outc, cost, k)
                    if best is None or key < best[0]:
                        best = (key, combo, row)
        allocs = []
        if best:
            for o in best[1]:
                for lg in o["legs"]:
                    allocs.append({"ad_id": lg["ad_id"], "scope_id": lg["scope_id"], "amount_c": lg["amount_c"]})
                    lg["pair"]["allocated_c"] = lg["pair"].get("allocated_c", 0) + lg["amount_c"]
                    lg["pair"]["booked_option"] = o["name"]
        self.booking = {"chosen": best[2] if best else None, "combinations": evaluated,
                        "blocked_options": {o["name"]: o["blocked"] for o in opts if o["blocked"]},
                        "rule": "options bought whole and at most once; overlapping options exclude each other; most "
                                "projected outcomes wins among combinations within budget, caps and the secondary limit"}
        for p in pairs:
            if not p.get("allocated_c") and not p["why_not"]:
                p["skip_reason"] = "not part of the chosen fixed booking option"
        return [p for p in pairs if not p["why_not"]], allocs

    # -- sensitivity ---------------------------------------------------
    def sensitivity(self, p, fundable):
        out = {}
        num, den = p["sec_num"], p["sec_den"]
        if num is not None and den:
            k = None
            if self.op == "<=":
                for k_ in range(1, den + 1):
                    if r2(100 * (num + k_) / den) > self.limit_pct:
                        k = k_
                        break
                if k is not None:
                    out["secondary_events_to_fail"] = k
                    out["secondary_rate_if_flipped"] = r2(100 * (num + k) / den)
            else:
                for k_ in range(1, num + 1):
                    if r2(100 * (num - k_) / den) < self.limit_pct:
                        k = k_
                        break
                if k is not None:
                    out["secondary_successes_lost_to_fail"] = k
                    out["secondary_rate_if_flipped"] = r2(100 * (num - k) / den)
            out["secondary_headroom_points"] = r2(abs(self.limit_pct - p["sec_rate"]))
        n, spend = p["outcomes"], p["spend_c"] / 100
        others = [q for q in fundable if q["scope_id"] == p["scope_id"] and q is not p and not q.get("allocated_c")]
        if self.objective == "cost_per_outcome" and n:
            alt = min(others, key=lambda q: q["spend_c"] / q["outcomes"], default=None)
            if alt:
                alt_cpo = alt["spend_c"] / alt["outcomes"] / 100
                for k_ in range(1, n + 1):
                    if n - k_ <= 0 or spend / (n - k_) > alt_cpo:
                        out["outcomes_lost_to_lose_rank"] = k_
                        out["rank_alternative"] = alt["ad_id"]
                        break
            if n > 1:
                out["cpo_if_one_fewer_outcome"] = r2(spend / (n - 1))
        if self.objective == "net_value" and n is not None and p["value_per_outcome"] is not None:
            unit = p["value_per_outcome"] - p["incentive_per_outcome"]
            out["net_change_per_reversed_outcome"] = r2(-unit)
            if unit > 0:
                out["outcomes_lost_to_negative_net"] = max(0, math.floor(n - spend / unit) + 1) if n * unit > spend else 0
        if self.objective == "max_confirmed_outcomes" and n is not None and others:
            alt = max(others, key=lambda q: q["outcomes"])
            if n - alt["outcomes"] + 1 > 0:  # a negative margin means the rank came from another rule (projection)
                out["outcomes_lost_to_lose_rank"] = n - alt["outcomes"] + 1
                out["rank_alternative"] = alt["ad_id"]
        return out

    # -- tests (R7) ----------------------------------------------------
    def test_plan(self, allocated_c):
        t = self.j.get("test")
        if not t:
            return None
        available_c = self.budget_c - allocated_c
        arms = int(t.get("arms") or 2)
        options = []
        for o in t.get("options") or []:
            fees_c = cents(o.get("fees_usd") or 0)
            if o.get("cost_total_usd") is not None:
                media_c = cents(o["cost_total_usd"])
            elif o.get("cost_per_arm_usd") is not None:
                media_c = cents(o["cost_per_arm_usd"]) * arms
            else:
                media_c = None
            est_c = None if media_c is None else media_c + fees_c
            row = {"name": o.get("name") or "test", "source_id": o.get("source_id"),
                   "estimated_cost_usd": None if est_c is None else dollars(est_c),
                   "fits_budget": None if est_c is None else est_c <= available_c}
            mn, av, rate = o.get("min_units_per_arm"), o.get("available_units_per_arm"), o.get("units_per_arm_per_day")
            if mn is not None and av is not None:
                row["enough_inventory"] = av >= mn
            if mn is not None and rate:
                row["delivery_days"] = math.ceil(mn / rate)
            start = o.get("start_date")
            review = o.get("review_days")
            if start and row.get("delivery_days") is not None and review is not None:
                res = d(start) + timedelta(days=row["delivery_days"] + int(review))
                row["result_date"] = res.isoformat()
            elif o.get("result_date"):
                row["result_date"] = o["result_date"]
            if t.get("needed_by") and row.get("result_date"):
                row["fits_deadline"] = row["result_date"] <= t["needed_by"]
            row["feasible"] = all(row.get(k) is not False for k in ("fits_budget", "enough_inventory", "fits_deadline"))
            row["min_units_per_arm"] = mn
            options.append(row)
        feasible = [o for o in options if o["feasible"]]
        chosen = max(feasible, key=lambda o: ((o["min_units_per_arm"] or 0), o["estimated_cost_usd"] or 0)) if feasible else None
        base = chosen or (min(options, key=lambda o: o["estimated_cost_usd"] or 0) if options else None)
        out = {"arms": arms, "available_for_test_usd": dollars(available_c), "options": options,
               "chosen": chosen["name"] if chosen else None, "needed_by": t.get("needed_by")}
        if base:
            out["estimated_cost_usd"] = base["estimated_cost_usd"]
            out["fits_budget"] = base["fits_budget"]
            if "fits_deadline" in base:
                out["fits_deadline"] = base["fits_deadline"]
            if base["estimated_cost_usd"] is not None:
                short = base["estimated_cost_usd"] * 100 - available_c
                out["shortfall_usd"] = dollars(max(0, int(short)))
                out["affordable_per_arm_usd"] = dollars(available_c // arms)
        return out

    # -- comparisons and video ------------------------------------------
    def comparisons(self):
        byc: dict[str, dict] = {}
        for a in self.ev["ab_tests"]:
            c = byc.setdefault(a["comparison_id"], {"comparison_id": a["comparison_id"], "arms": {},
                                                    "reported_on": a["reported_on"]})
            arm = c["arms"].setdefault(a["arm_id"], {"arm_id": a["arm_id"], "delivery_ids": [],
                                                     "changed_element": a["changed_element"],
                                                     "held_fixed": a["held_fixed"],
                                                     "assignment_method": a["assignment_method"]})
            arm["delivery_ids"].append(a["delivery_id"])
        dels = {x["delivery_id"]: x for x in self.ev["deliveries"]}
        out = []
        for cid, c in sorted(byc.items()):
            arms = []
            for arm_id, arm in sorted(c["arms"].items()):
                ds = [dels[i] for i in arm["delivery_ids"] if i in dels]
                spend_c = sum(cents(x["spend_usd"]) for x in ds)
                orows = [self.outcome_row(i) for i in arm["delivery_ids"]]
                srows = [self.secondary_row(i) for i in arm["delivery_ids"]]
                n = None if any(o is None or o["count"] is None for o in orows) else sum(o["count"] for o in orows)
                ostat = "confirmed" if n is not None else ("pending" if all(o is not None for o in orows) else "unavailable")
                if any(r is None for r in srows):
                    sstat, sn, sd = "unavailable", None, None
                elif any(r["numerator"] is None for r in srows):
                    sstat, sn, sd = "pending", None, sum(r["denominator"] or 0 for r in srows)
                else:
                    sn, sd = sum(r["numerator"] for r in srows), sum(r["denominator"] for r in srows)
                    sstat = "confirmed" if sd else "unavailable"
                rate = r2(100 * sn / sd) if sstat == "confirmed" else None
                val, _ = self.outcome_value(ds[0]["ad_id"]) if ds else (None, None)
                arms.append({**arm, "ad_ids": sorted({x["ad_id"] for x in ds}),
                             "scope_ids": sorted({x["scope_id"] for x in ds}),
                             "spend_usd": dollars(spend_c), "outcomes": n, "outcome_status": ostat,
                             "cpo": r2(spend_c / 100 / n) if n else None,
                             "net_value": r2(n * val - spend_c / 100) if (n is not None and val is not None) else None,
                             "sec_num": sn, "sec_den": sd, "sec_status": sstat, "sec_rate": rate,
                             "meets_limit": self.meets(rate),
                             "outcome_report_ids": [o["report_id"] for o in orows if o],
                             "secondary_report_ids": [r["report_id"] for r in srows if r]})
            out.append({"comparison_id": cid, "reported_on": c["reported_on"], "arms": arms})
        return out

    def video(self):
        out = []
        by: dict[str, list] = {}
        for s in self.ev["video_segments"]:
            by.setdefault(s["delivery_id"], []).append(s)
        dels = {x["delivery_id"]: x for x in self.ev["deliveries"]}
        for did, segs in sorted(by.items()):
            dl = dels.get(did, {})
            rows = []
            for s in sorted(segs, key=lambda s: s["segment_start_ms"]):
                st = s["playbacks_at_start"]
                rows.append({"segment_report_id": s["segment_report_id"],
                             "window": f"{fmt_ts(s['segment_start_ms'])}–{fmt_ts(s['segment_end_ms'])}",
                             "start_ms": s["segment_start_ms"], "end_ms": s["segment_end_ms"],
                             "playbacks_at_start": st, "playbacks_at_end": s["playbacks_at_end"],
                             "retention_pct": r2(100 * s["playbacks_at_end"] / st) if st else None,
                             "cta_clicks": s["cta_clicks"],
                             "cta_per_100_playbacks": r2(100 * s["cta_clicks"] / st) if (st and s["cta_clicks"] is not None) else None})
            best = max((r for r in rows if r["cta_per_100_playbacks"] is not None),
                       key=lambda r: r["cta_per_100_playbacks"], default=None)
            out.append({"delivery_id": did, "ad_id": dl.get("ad_id"), "scope_id": dl.get("scope_id"),
                        "segments": rows, "best_cta_segment": best["segment_report_id"] if best else None,
                        "best_is_opening": bool(best and best["start_ms"] == 0)})
        return out

    # -- evidence references ---------------------------------------------
    def evidence_refs(self, pairs, allocs, comps, video, test):
        req = self.req
        refs = [{"source_id": req["case_id"],
                 "detail": f"Budget ${dollars(self.budget_c)}, objective {self.objective}, "
                           f"{req['secondary_metric']} {self.op} {self.limit_pct:g}%, evidence cutoff {nice_date(self.as_of)}."}]
        if self.ev["brief"].get("file"):
            refs.append({"source_id": f"campaign_briefs/{self.ev['brief']['file']}",
                         "detail": f"Brief for {req['campaign_id']}: goal, qualifying outcome and budget."})
        seen = {r["source_id"] for r in refs}

        def add(sid, detail):
            if sid and sid not in seen:
                seen.add(sid)
                refs.append({"source_id": sid, "detail": detail})

        scopes = {s["scope_id"]: s for s in self.ev["scopes"]}
        for sid in sorted({p["scope_id"] for p in pairs}, key=num_suffix):
            s = scopes[sid]
            cap = "no scope cap" if s["max_spend_usd"] is None else f"spend cap ${dollars(cents(s['max_spend_usd']))}"
            add(sid, f"Eligible placement in {s['region']} ({s['platform']} {s['channel']}, {s['audience']}); {cap}.")
        for p in pairs:
            for rid in p["outcome_report_ids"]:
                v = p["outcomes"] if p["outcome_status"] == "confirmed" else p["outcome_status"]
                add(rid, f"{p['region']} {req['success_event']} for {p['ad_id']}: {v}.")
            for rid in p["secondary_report_ids"]:
                if p["sec_status"] == "confirmed":
                    add(rid, f"{req['secondary_metric']} for {p['ad_id']} in {p['region']}: {p['sec_num']} of {p['sec_den']} "
                             f"({p['sec_rate']}%) over {p['sec_window_days']} days.")
                elif p["sec_status"] == "pending":
                    add(rid, f"{req['secondary_metric']} for {p['ad_id']} in {p['region']} is pending; expected "
                             f"{nice_date(p['sec_settles_on']) if p.get('sec_settles_on') else 'later'}.")
            if p["limit"]:
                l = p["limit"]
                amt = "no spend amount" if l["max_spend_usd"] is None else f"${dollars(cents(l['max_spend_usd']))}"
                add(l["limit_id"], f"Governing limit for {p['ad_id']} in {p['region']}: {amt}, effective {l['effective_on']}.")
        dels = {x["delivery_id"]: x for x in self.ev["deliveries"]}
        for p in pairs:  # every delivery that was evaluated in an eligible scope, funded or not
            for did in p["delivery_ids"]:
                x = dels[did]
                add(did, f"{x['ad_id']} ran in {p['region']} on {nice_date(x['delivery_date'])}: "
                         f"${dollars(cents(x['spend_usd']))} spent, {x['impressions']:,} impressions, {x['clicks']:,} clicks.")
        for c in comps:
            add(c["comparison_id"], f"Completed comparison with arms {', '.join(a['arm_id'] for a in c['arms'])}.")
        for v in video:  # the opening and the best CTA segment are the comparison behind any edit
            keep = {v["best_cta_segment"]} | ({v["segments"][0]["segment_report_id"]} if v["segments"] else set())
            for seg in v["segments"]:
                if seg["segment_report_id"] in keep:
                    add(seg["segment_report_id"], f"{v['ad_id']} segment {seg['window']}: {seg['cta_clicks']} CTA clicks from "
                                                  f"{seg['playbacks_at_start']} playbacks at start.")
        rows_by_id = {r["report_id"]: r for r in self.ev["outcomes"] + self.ev["secondary"]}
        for u in self.j["untrusted_rows"]:
            r = rows_by_id.get(u["source_id"]) or {}
            pending = (r.get("count") is None) if "count" in r else ("numerator" in r and r.get("numerator") is None)
            if pending and r:
                # a null row that a later reported row of the same delivery and event already replaced is not pending
                grp = lambda x: (x.get("delivery_id"), x.get("event") or x.get("metric"))
                pending = not any(o is not r and grp(o) == grp(r) and (o.get("reported_on") or "") >= (r.get("reported_on") or "")
                                  and (o.get("count") if "count" in o else o.get("numerator")) is not None
                                  for o in self.ev["outcomes"] + self.ev["secondary"])
            add(u["source_id"], (f"Pending, settles {r.get('settles_on')}: " if pending and r else "Excluded: ") + u["reason"])
        if test:
            for o in test["options"]:
                if o.get("source_id") and o["source_id"] != "question":
                    add(o["source_id"], f"Test option {o['name']}: estimated ${o['estimated_cost_usd']}.")
        return refs

    # -- main ---------------------------------------------------------------
    def ineligible(self):
        """Delivered (ad, scope) pairs in ineligible scopes: never fundable, summarised so the plan can explain them."""
        scopes = {s["scope_id"]: s for s in self.ev["scopes"]}
        groups: dict[tuple, list] = {}
        for dl in self.ev["deliveries"]:
            if (self.rules.enforce_cutoff and dl["delivery_date"] > self.as_of) or scopes[dl["scope_id"]]["eligible"] == 1:
                continue
            groups.setdefault((dl["ad_id"], dl["scope_id"]), []).append(dl)
        out = []
        for (ad_id, scope_id), dls in sorted(groups.items(), key=lambda kv: (kv[0][1], kv[0][0])):
            s = scopes[scope_id]
            orows = [self.outcome_row(x["delivery_id"]) for x in dls]
            srows = [self.secondary_row(x["delivery_id"]) for x in dls]
            n = None if any(o is None or o["count"] is None for o in orows) else sum(o["count"] for o in orows)
            num = None if any(r is None or r["numerator"] is None for r in srows) else sum(r["numerator"] for r in srows)
            den = None if num is None else sum(r["denominator"] for r in srows)
            spend_c = sum(cents(x["spend_usd"]) for x in dls)
            out.append({"ad_id": ad_id, "scope_id": scope_id, "region": s.get("region"), "country": s.get("country"),
                        "audience": s.get("audience"), "eligible": False, "scope_cap_usd": s.get("max_spend_usd"),
                        "delivery_ids": [x["delivery_id"] for x in dls],
                        "outcome_report_ids": [o["report_id"] for o in orows if o],
                        "secondary_report_ids": [r["report_id"] for r in srows if r],
                        "spend_usd": dollars(spend_c), "qualifying_outcomes": n,
                        "cost_per_outcome": r2(spend_c / 100 / n) if n else None,
                        "secondary_numerator": num, "secondary_denominator": den,
                        "secondary_rate_pct": r2(100 * num / den) if (num is not None and den) else None,
                        "not_fundable_because": "scope is not eligible for this request"})
        return out

    def funded_totals(self, pairs) -> dict | None:
        """Pooled figures across the funded bookings, and the room each booking has left (scope cap and ad limit)."""
        funded = [p for p in pairs if p.get("allocated_c")]
        if not funded:
            return None
        scope_used = {}
        for p in funded:
            scope_used[p["scope_id"]] = scope_used.get(p["scope_id"], 0) + p["allocated_c"]
        for p in funded:
            rooms = []
            if p.get("scope_cap_c") is not None:
                rooms.append(p["scope_cap_c"] - scope_used[p["scope_id"]])
            if p.get("limit_c") is not None:
                rooms.append(p["limit_c"] - p["allocated_c"])
            if p.get("indivisible_c") is not None:
                rooms.append(0)
            p["room_to_expand_c"] = max(0, min(rooms)) if rooms else None
        outs = [p["outcomes"] for p in funded]
        num = [p["sec_num"] for p in funded]
        den = [p["sec_den"] for p in funded]
        spend = sum(p["spend_c"] for p in funded)
        tot = {"bookings": len(funded), "historical_spend_usd": dollars(spend),
               "qualifying_outcomes": None if any(o is None for o in outs) else sum(outs),
               "secondary_numerator": None if any(x is None for x in num) else sum(num),
               "secondary_denominator": None if any(x is None for x in den) else sum(den)}
        if tot["secondary_numerator"] is not None and tot["secondary_denominator"]:
            tot["secondary_rate_pct"] = r2(100 * tot["secondary_numerator"] / tot["secondary_denominator"])
        if tot["qualifying_outcomes"]:
            tot["cost_per_outcome"] = r2(spend / 100 / tot["qualifying_outcomes"])
        tot["room_to_expand_usd"] = {f"{p['ad_id']}@{p['scope_id']}": (None if p["room_to_expand_c"] is None
                                                                        else dollars(p["room_to_expand_c"])) for p in funded}
        return tot

    def plan(self) -> dict:
        pairs = self.build_pairs()
        for p in pairs:
            p["why_not"] = self.fund_reasons(p)
            p["projected_outcomes"] = self.projected_outcomes(p) if not p["why_not"] else None
            if self.projection_mode():
                # Report the projection the request asks for, for every evaluated pair
                p["projected_display"] = self.projected_outcomes(p)
                if self.projection_mode() == "total_net_value":
                    p["projected_net"] = self.projected_net(p)
                    if not p["why_not"] and (p["projected_net"] is None or p["projected_net"] <= 0):
                        p["why_not"].append("projected net value for the booking is not positive")
        book = self.j.get("booking_options")
        self.booking = None
        if book:
            # R16: projected counts of fixed options replace historical gates other than the hard blocks
            fundable, allocs = self.allocate_booking(pairs, book)
        else:
            fundable, allocs = self.allocate(pairs)
        for p in pairs:
            if p.get("allocated_c") and not book:
                p["sensitivity"] = self.sensitivity(p, fundable)
        allocated_c = sum(a["amount_c"] for a in allocs)
        test = self.test_plan(allocated_c)
        comps = self.comparisons()
        video = self.video()
        for p in pairs:
            if p["sec_status"] == "pending" and p.get("sec_settles_on"):
                p["sec_arrives_after_deadline"] = p["sec_settles_on"] > self.deadline
        funded_totals = self.funded_totals(pairs)
        return {
            "case_id": self.req["case_id"], "rules": asdict(self.rules),
            "budget_usd": dollars(self.budget_c), "objective": self.objective,
            "allocations": [{"ad_id": a["ad_id"], "scope_id": a["scope_id"], "amount_usd": dollars(a["amount_c"])} for a in allocs],
            "allocated_usd": dollars(allocated_c),
            "unallocated_usd": dollars(self.budget_c - allocated_c),
            "pairs": pairs, "test": test, "comparisons": comps, "video": video, "funded_totals": funded_totals,
            "ineligible": self.ineligible(), "booking": self.booking,
            "evidence_refs": self.evidence_refs(pairs, allocs, comps, video, test),
            "notes": self.notes,
        }


def compute_plan(ev: dict, judg: dict | None = None, rules: Rules = DEFAULT_RULES) -> dict:
    return Core(ev, judg, rules).plan()


# ---------------------------------------------------------------- output fields
def decision_metrics(plan: dict, req: dict) -> list[dict]:
    obj = req["objective"]
    unit = "count" if obj == "max_confirmed_outcomes" else "USD"
    out = []
    for p in plan["pairs"]:
        if obj == "cost_per_outcome":
            val = p["cpo"]
        elif obj == "net_value":
            val = p["net_value"]
        else:
            val = p["outcomes"]
        pstat = p["outcome_status"]
        if pstat == "confirmed" and val is None:
            pstat = "unavailable"
        m = {"ad_variant_id": p["ad_id"], "scope": {"scope_id": p["scope_id"]},
             "spend_usd": r2(p["spend_c"] / 100), "qualifying_outcomes": p["outcomes"],
             "primary": {"name": obj, "unit": unit, "value": val if pstat == "confirmed" else None, "status": pstat},
             "secondary": {"name": req["secondary_metric"], "unit": "percent",
                           "value": p["sec_rate"], "status": p["sec_status"],
                           "limit": float(req["secondary_limit_pct"]), "operator": req["secondary_operator"],
                           "meets_limit": p["meets_limit"] if (p["sec_status"] == "confirmed"
                                                               or p.get("sec_worst_case") is not None) else None}}
        if p.get("sec_worst_case") is not None:
            m["secondary"].update(best_case=p["sec_best_case"], worst_case=p["sec_worst_case"])
        proj = p.get("projected_net") if obj == "net_value" else p.get("projected_display")
        if "projected_display" in p and pstat == "confirmed" and proj is not None:
            m["primary"].update(value=proj, status="projected", historical_value=val,
                                basis="booking price x historical outcomes per dollar, rounded down"
                                      + (", x (value - incentive) - booking price" if obj == "net_value" else ""))
        if p["sec_status"] == "confirmed":
            m["secondary"]["numerator"] = p["sec_num"]
            m["secondary"]["denominator"] = p["sec_den"]
        if p.get("sensitivity"):
            m["sensitivity"] = p["sensitivity"]
        out.append(m)
    return out


def allocations_json(plan: dict) -> list[dict]:
    return [{"ad_variant_id": a["ad_id"], "scope": {"scope_id": a["scope_id"]}, "allocation_usd": a["amount_usd"]}
            for a in plan["allocations"]]
