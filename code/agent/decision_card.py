"""Model call 1: the decision card, plus the creative-compliance round and the validator.

The model returns judgements; validate() keeps only those it can trace to a verbatim
source phrase and whose numbers appear in that source. Rejected items are logged to
the trace with the reason. fallback_judgements() is the deterministic stand-in used
when the model is unavailable (conservative: unverifiable creative requirements block
funding).
"""
from __future__ import annotations

import json
import re
from datetime import date
from pathlib import Path

from .data import CODE_DIR
from .llm import LLM
from .media import file_sha
from .core import RANK_MODES

SYSTEM = (CODE_DIR / "prompts" / "decision_card.md").read_text(encoding="utf-8")
CHECK_SYSTEM = (CODE_DIR / "prompts" / "creative_check.md").read_text(encoding="utf-8")
VARIANT_SYSTEM = (CODE_DIR / "prompts" / "creative_variant.md").read_text(encoding="utf-8")

S = {"type": "string"}
SN = {"type": ["string", "null"]}
N = {"type": "number"}
NN = {"type": ["number", "null"]}
IN = {"type": ["integer", "null"]}

CARD_SCHEMA = {
    "type": "object",
    "properties": {
        "outcome_values": {"type": "array", "items": {"type": "object", "properties": {
            "ad_id": SN, "value_usd": N, "effective_on": SN, "quote": S}, "required": ["ad_id", "value_usd", "quote"]}},
        "incentives": {"type": "array", "items": {"type": "object", "properties": {
            "ad_id": SN, "value_usd": N, "quote": S}, "required": ["value_usd", "quote"]}},
        "min_outcomes": {"type": ["object", "null"], "properties": {"value": {"type": "integer"}, "quote": S},
                         "required": ["value", "quote"]},
        "caps": {"type": "array", "items": {"type": "object", "properties": {
            "scope_id": SN, "ad_id": SN, "amount_usd": N, "effective_on": SN, "quote": S},
            "required": ["amount_usd", "quote"]}},
        "selection": {"type": ["object", "null"], "properties": {
            "max_placements": IN, "rank_by": {"type": "string", "enum": list(RANK_MODES)}, "quote": S},
            "required": ["rank_by", "quote"]},
        "test": {"type": ["object", "null"], "properties": {
            "needed_by": SN, "arms": {"type": "integer"}, "quote": S,
            "options": {"type": "array", "items": {"type": "object", "properties": {
                "name": S, "cost_total_usd": NN, "cost_per_arm_usd": NN, "fees_usd": NN,
                "min_units_per_arm": IN, "available_units_per_arm": IN, "units_per_arm_per_day": IN,
                "start_date": SN, "review_days": IN, "source_id": S, "quote": S},
                "required": ["name", "source_id", "quote"]}}},
            "required": ["arms", "quote", "options"]},
        "untrusted_rows": {"type": "array", "items": {"type": "object", "properties": {
            "source_id": S, "reason": S, "quote": S}, "required": ["source_id", "reason", "quote"]}},
        "limit_conditions": {"type": "array", "items": {"type": "object", "properties": {
            "limit_id": S, "kind": {"type": "string", "enum": ["indivisible", "creative_requirement", "test_inventory", "other"]},
            "block_usd": NN, "requirement": SN, "quote": S}, "required": ["limit_id", "kind", "quote"]}},
        "governing_limits": {"type": "array", "items": {"type": "object", "properties": {
            "scope_id": S, "ad_id": S, "limit_id": S, "quote": S}, "required": ["scope_id", "ad_id", "limit_id", "quote"]}},
        "inspect_creative": {"type": "array", "items": {"type": "object", "properties": {
            "ad_id": S, "limit_id": SN, "requirement": S}, "required": ["ad_id", "requirement"]}},
        "notes": {"type": "array", "items": S},
    },
    "required": ["outcome_values", "incentives", "min_outcomes", "caps", "selection", "test", "untrusted_rows",
                 "limit_conditions", "governing_limits", "inspect_creative"],
}

CHECK_SCHEMA = {
    "type": "object",
    "properties": {"checks": {"type": "array", "items": {"type": "object", "properties": {
        "ad_id": S, "limit_id": SN, "complies": {"type": ["boolean", "null"]}, "window_checked": SN, "reason": S,
        "evidence": S},
        "required": ["ad_id", "complies", "reason", "evidence"]}}},
    "required": ["checks"],
}


ESCALATE_SYSTEM = (CODE_DIR / "prompts" / "creative_escalation.md").read_text(encoding="utf-8")
ESCALATE_SCHEMA = {
    "type": "object",
    "properties": {"complies": {"type": ["boolean", "null"]}, "frame_time": SN, "observation": S, "reason": S},
    "required": ["complies", "observation", "reason"],
}
HEDGE_RE = re.compile(r"\b(uncertain|unclear|ambiguous|mixed|can(?:'|’)?t (?:confirm|tell|verify|be sure|settle)|"
                      r"cannot (?:confirm|tell|verify|be sure|settle)|not (?:clear|sure|certain)|unable to (?:confirm|verify|tell))\b",
                      re.I)


QREQ_RE = re.compile(r"Placement approval requires the shipped creative to use ([^.?!]+)[.?!]")


def question_creative_requirement(question: str) -> dict | None:
    """Deterministic, quoted: 'Placement approval requires the shipped creative to use X.'"""
    m = QREQ_RE.search(question or "")
    if not m:
        return None
    return {"requirement": f"The shipped creative must use {m.group(1).strip()}", "quote": m.group(0),
            "source_id": "question"}


NUMWORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10}
BOUND_RES = {
    "cohort": re.compile(r"fixed (\d+)-[\w-]+ cohort: (\d+) have been adjudicated and (\w+) are unresolved\."),
    "per_item": re.compile(r"each unresolved [\w-]+ can add at most (\w+) [\w-]+ and that the denominator stays (\d+)\."),
    "known": re.compile(r"records (\d+) [\w-]+ among the (\d+) adjudicated [\w-]+\."),
    "ask": re.compile(r"[^.]*worst-case rate to be at or below[^.]*\."),
}


def _num(x: str):
    return int(x) if x.isdigit() else NUMWORDS.get(x.lower())


def question_secondary_bound(question: str) -> dict | None:
    """R15, deterministic and quoted: a fixed cohort with N unresolved items, each adding at most k events, a fixed
    denominator and a known count, and a request to judge the worst-case rate."""
    ms = {k: rx.search(question or "") for k, rx in BOUND_RES.items()}
    if not all(ms.values()):
        return None
    unresolved, per = _num(ms["cohort"].group(3)), _num(ms["per_item"].group(1))
    if unresolved is None or per is None:
        return None
    return {"known": int(ms["known"].group(1)), "max_additional": unresolved * per,
            "denominator": int(ms["per_item"].group(2)),
            "quote": " ".join(m.group(0).strip() for m in ms.values()), "source_id": "question"}


TEST_PRICE_RE = re.compile(r"A useful comparison requires at least \$(\d+(?:\.\d+)?) of media per arm"
                           r"(?: plus a one-time \$(\d+(?:\.\d+)?) setup fee)?\.")


def question_test_price(question: str, test: dict | None) -> dict | None:
    """Deterministic and quoted: fill the test price from the request when the card gave no priced option."""
    m = TEST_PRICE_RE.search(question or "")
    if not m or (test and any(o.get("cost_per_arm_usd") or o.get("cost_total_usd") for o in test.get("options") or [])):
        return test
    t = dict(test or {"arms": 2, "needed_by": None, "source_id": "question"})
    t.setdefault("arms", 2)
    t["quote"] = t.get("quote") or m.group(0)
    t["options"] = [{"name": "test slot", "source_id": "question", "quote": m.group(0),
                     "cost_per_arm_usd": float(m.group(1)), "fees_usd": float(m.group(2)) if m.group(2) else None,
                     "cost_total_usd": None, "min_units_per_arm": None, "available_units_per_arm": None,
                     "units_per_arm_per_day": None, "start_date": None, "review_days": None}]
    return t


PROJECT_NET_RE = re.compile(r"project whole qualifying outcomes by multiplying its reservation price by historical "
                            r"outcomes per historical ad dollar and rounding down\.")


def question_projection(request: dict, selection: dict | None) -> dict | None:
    """Deterministic: a net-value request that defines a projection for each reservation ranks on projected net."""
    m = PROJECT_NET_RE.search(request.get("question") or "")
    if not m or request.get("objective") != "net_value":
        return selection
    sel = dict(selection or {"max_placements": None, "source_id": "question"})
    sel.update(rank_by="total_net_value", quote=sel.get("quote") or m.group(0))
    return sel


_N = r"(\d+(?:\.\d+)?)"
BOOK_SINGLE_RE = re.compile(r"([A-Z][^.:]{0,60}): spend \$" + _N + r" on (ad_\d+) in ([A-Z][\w .'-]*?) for (\d+) qualifying "
                            r"[\w -]+? from (\d+) [\w -]+? with (\d+) expected [\w -]+?\.")
BOOK_BUNDLE_RE = re.compile(r"([A-Z][^.:]{0,60}): spend \$" + _N + r" on ([A-Z][\w .'-]*?) (ad_\d+) for (\d+) qualifying [\w -]+? "
                            r"and \$" + _N + r" on ([A-Z][\w .'-]*?) (ad_\d+) for (\d+)\. The bundle projects (\d+) [\w -]+? "
                            r"from (\d+) ([A-Z][\w .'-]*?) [\w-]+ and (\d+) from (\d+) ([A-Z][\w .'-]*?) [\w-]+\.")
BOOK_MARKET_CAP_RE = re.compile(r"(?:also )?an? " + _N + r"% [\w -]+? cap in every funded market")


def question_booking_options(question: str) -> dict | None:
    """R16, deterministic and quoted: fixed booking options with projected counts that cannot be prorated."""
    q = question or ""
    if not re.search(r"fixed booking options", q) or not re.search(r"cannot be prorated", q):
        return None
    opts = []
    for m in BOOK_SINGLE_RE.finditer(q):
        opts.append({"name": m.group(1).strip(), "quote": m.group(0), "legs": [
            {"ad_id": m.group(3), "region": m.group(4).strip(), "cost_usd": float(m.group(2)), "outcomes": int(m.group(5)),
             "sec_den": int(m.group(6)), "sec_num": int(m.group(7))}]})
    for m in BOOK_BUNDLE_RE.finditer(q):
        g = m.groups()
        counts = {g[11].strip(): (int(g[9]), int(g[10])), g[14].strip(): (int(g[12]), int(g[13]))}
        legs = []
        for cost, region, ad, outc in ((g[1], g[2], g[3], g[4]), (g[5], g[6], g[7], g[8])):
            num_den = counts.get(region.strip())
            if num_den is None:
                return None
            legs.append({"ad_id": ad, "region": region.strip(), "cost_usd": float(cost), "outcomes": int(outc),
                         "sec_num": num_den[0], "sec_den": num_den[1]})
        opts.append({"name": g[0].strip(), "quote": m.group(0), "legs": legs})
    if len(opts) < 2:
        return None
    cap = BOOK_MARKET_CAP_RE.search(q)
    return {"options": opts, "at_most_once": bool(re.search(r"at most once", q)), "source_id": "question",
            "market_cap_pct": float(cap.group(1)) if cap else None, "market_cap_quote": cap.group(0) if cap else None}


def candidate_ads(ev: dict) -> list[str]:
    elig = {s["scope_id"] for s in ev["scopes"] if s["eligible"] == 1}
    return sorted({d["ad_id"] for d in ev["deliveries"] if d["scope_id"] in elig and d.get("ad_source", "campaign") == "campaign"})


def undecided(check: dict) -> str | None:
    """A check is undecided when it returns null, or when its own stated reason says it cannot confirm."""
    if check.get("complies") is None:
        return "complies is null"
    m = HEDGE_RE.search(check.get("reason") or "")
    return f"reason says: {m.group(0)!r}" if m else None


def _mmss(sec: int) -> str:
    return f"{sec // 60:02d}:{sec % 60:02d}"


def _secs(t: str | None) -> int | None:
    m = re.match(r"^\s*(\d+):(\d{2})", t or "")
    return int(m.group(1)) * 60 + int(m.group(2)) if m else None


# ---------------------------------------------------------------- text helpers
def norm(s: str) -> str:
    s = (s or "").lower()
    for a, b in (("‘", "'"), ("’", "'"), ("“", '"'), ("”", '"'), ("–", "-"), ("—", "-"), (" ", " ")):
        s = s.replace(a, b)
    s = re.sub(r"\s+", " ", s).strip()
    return s.strip(" .;:,")


def contains(source: str, quote: str) -> bool:
    q = norm(quote)
    return bool(q) and q in norm(source)


def _loose(s: str) -> str:
    s = norm(s).replace("\\\"", " ").replace('\\n', " ")
    s = re.sub(r"[^a-z0-9$%:.\-/ ]+", " ", s)
    return re.sub(r"\s+", " ", s).strip(" .")


def contains_pieces(source: str, quote: str) -> bool:
    """Quote may join several description entries: every sentence of it must appear in the source,
    ignoring quote marks and JSON punctuation. Each piece needs three words, so fragments cannot pass."""
    src = _loose(source)
    pieces = [p for p in (_loose(x) for x in re.split(r"(?<=[.!?])\s+", quote or "")) if p]
    return bool(pieces) and all(len(p.split()) >= 3 and p in src for p in pieces)


NUM_RE = re.compile(r"(?<![\w.])-?\$?\d[\d,]*(?:\.\d+)?")


def numbers_in(text: str) -> set[float]:
    out = set()
    for m in NUM_RE.findall(text or ""):
        try:
            out.add(round(float(m.replace("$", "").replace(",", "")), 2))
        except ValueError:
            pass
    return out


WORD_NUMS = {"zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
             "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "fifteen": 15, "twenty": 20}


def number_supported(value, text: str) -> bool:
    if value is None:
        return True
    v = round(float(value), 2)
    if v in numbers_in(text):
        return True
    words = set(re.findall(r"[a-z]+", (text or "").lower()))
    return any(WORD_NUMS.get(w) == v for w in words)


def date_supported(iso: str | None, text: str) -> bool:
    if not iso:
        return True
    try:
        dt = date.fromisoformat(iso)
    except ValueError:
        return False
    t = (text or "").lower()
    forms = {iso, f"{dt.strftime('%B').lower()} {dt.day}", f"{dt.strftime('%b').lower()} {dt.day}",
             f"{dt.day} {dt.strftime('%B').lower()}"}
    return any(f in t for f in forms)


# ---------------------------------------------------------------- context
def card_context(ev: dict) -> dict:
    req = ev["request"]
    as_of = req["as_of"]
    eligible = {s["scope_id"] for s in ev["scopes"] if s["eligible"] == 1}
    return {
        "request": {k: req[k] for k in ("case_id", "question", "as_of", "decision_deadline", "budget_usd", "objective",
                                         "success_event", "outcome_value_usd", "incentive_cost_usd", "secondary_metric",
                                         "secondary_operator", "secondary_limit_pct")},
        "brief": ev["brief"].get("text"),
        "scopes": [{k: s[k] for k in ("scope_id", "country", "region", "audience", "platform", "channel", "os", "language",
                                      "age_band", "eligible", "max_spend_usd")} for s in ev["scopes"]],
        "ads": [{k: a[k] for k in ("ad_id", "ad_copy", "cta", "media_path")} for a in ev["ads"]],
        "deliveries": [{k: d[k] for k in ("delivery_id", "scope_id", "ad_id", "delivery_date", "spend_usd", "clicks")}
                       for d in ev["deliveries"]],
        "outcome_rows": [{k: o[k] for k in ("report_id", "delivery_id", "event", "count", "reported_on", "settles_on",
                                            "measurement_definition")}
                         for o in ev["outcomes"] if o["event"] == req["success_event"] or o["measurement_definition"]],
        "secondary_rows": [{k: s[k] for k in ("report_id", "delivery_id", "metric", "numerator", "denominator",
                                              "window_days", "reported_on", "settles_on")} for s in ev["secondary"]],
        "ad_limits": [{**{k: l[k] for k in ("limit_id", "scope_id", "ad_id", "max_spend_usd", "remaining_capacity",
                                            "effective_on", "reported_on", "reason")},
                       "in_effect_at_as_of": l["effective_on"] <= as_of,
                       "scope_eligible": l["scope_id"] in eligible} for l in ev["limits"]],
        "ab_tests": [{k: a[k] for k in ("comparison_id", "arm_id", "delivery_id", "changed_element", "held_fixed")}
                     for a in ev["ab_tests"]],
    }


# ---------------------------------------------------------------- validation
def validate(raw: dict, ev: dict) -> tuple[dict, list[dict]]:
    """Keep only traceable judgements. Returns (judgements, rejected)."""
    req = ev["request"]
    q = req["question"]
    brief = ev["brief"].get("text") or ""
    limits = {l["limit_id"]: l for l in ev["limits"]}
    rows = {o["report_id"]: o for o in ev["outcomes"]}
    rows.update({s["report_id"]: s for s in ev["secondary"]})
    ad_ids = {d["ad_id"] for d in ev["deliveries"]}
    scope_ids = {s["scope_id"] for s in ev["scopes"]}
    text_sources = {"question": q, "brief": brief, **{lid: l["reason"] for lid, l in limits.items()}}
    rejected: list[dict] = []
    out: dict = {"outcome_values": [], "incentives": [], "min_outcomes": None, "caps": [], "selection": None,
                 "test": None, "untrusted_rows": [], "limit_conditions": [], "governing_limits": [],
                 "creative_checks": [], "inspect_creative": []}

    def reject(field, item, why):
        rejected.append({"field": field, "item": item, "why": why})

    def find_source(quote):
        for sid, txt in text_sources.items():
            if contains(txt, quote):
                return sid, txt
        return None, None

    for field in ("outcome_values", "incentives"):
        for it in raw.get(field) or []:
            sid, txt = find_source(it.get("quote", ""))
            if not sid:
                reject(field, it, "quote not found verbatim in question, brief or limit text")
            elif it.get("ad_id") and it["ad_id"] not in ad_ids:
                reject(field, it, "unknown ad_id")
            elif not number_supported(it.get("value_usd"), it["quote"]) and not (
                    field == "incentives" and sid == "question" and req.get("incentive_cost_usd") not in (None, "")
                    and abs(float(req["incentive_cost_usd"]) - float(it.get("value_usd") or -1)) < 0.005):
                reject(field, it, "value not in quote")
            elif it.get("effective_on") and not date_supported(it["effective_on"], txt) and not (
                    sid in limits and it["effective_on"] in (limits[sid]["effective_on"], limits[sid]["reported_on"])):
                # a date that is not in the quote is accepted only when it is the dated row holding the quote
                reject(field, it, "effective date not in source")
            else:
                out[field].append({**it, "source_id": sid})
    mo = raw.get("min_outcomes")
    if mo:
        sid, _ = find_source(mo.get("quote", ""))
        if sid and number_supported(mo.get("value"), mo["quote"]):
            out["min_outcomes"] = {**mo, "source_id": sid}
        else:
            reject("min_outcomes", mo, "quote or value not traceable")
    for it in raw.get("caps") or []:
        sid, txt = find_source(it.get("quote", ""))
        if not sid or not number_supported(it.get("amount_usd"), it["quote"]):
            reject("caps", it, "quote or amount not traceable")
        elif (it.get("scope_id") and it["scope_id"] not in scope_ids) or (it.get("ad_id") and it["ad_id"] not in ad_ids):
            reject("caps", it, "unknown scope or ad")
        elif it.get("effective_on") and not date_supported(it["effective_on"], txt):
            reject("caps", it, "effective date not in source")
        else:
            out["caps"].append({**it, "source_id": sid})
    sel = raw.get("selection")
    if sel and (sel.get("rank_by") not in (None, "objective") or sel.get("max_placements")):
        sid, _ = find_source(sel.get("quote", ""))
        if sid and sel.get("rank_by", "objective") in RANK_MODES:
            out["selection"] = {**sel, "source_id": sid}
        else:
            reject("selection", sel, "quote not traceable or unknown mode")
    t = raw.get("test")
    if t:
        sid, txt = find_source(t.get("quote", ""))
        if not sid:
            reject("test", {k: v for k, v in t.items() if k != "options"}, "quote not traceable")
        else:
            needed_ok = date_supported(t.get("needed_by"), txt) or date_supported(t.get("needed_by"), q)
            opts = []
            for o in t.get("options") or []:
                src = text_sources.get(o.get("source_id")) or ""
                if not contains(src, o.get("quote", "")):
                    reject("test.options", o, "quote not in named source")
                    continue
                bad = [f for f in ("cost_total_usd", "cost_per_arm_usd", "fees_usd", "min_units_per_arm",
                                   "available_units_per_arm", "units_per_arm_per_day", "review_days")
                       if o.get(f) is not None and not number_supported(o[f], src)]
                if o.get("start_date") and not date_supported(o["start_date"], src):
                    bad.append("start_date")
                if bad == ["cost_total_usd"] and o.get("cost_per_arm_usd") is not None:
                    # a total the model multiplied out itself: drop it, the core computes arms x price
                    reject("test.options.cost_total_usd", {"name": o.get("name"), "cost_total_usd": o["cost_total_usd"]},
                           "derived total not in source; recomputed by the core from the per-arm price")
                    o = {**o, "cost_total_usd": None}
                    bad = []
                if bad:
                    reject("test.options", o, f"numbers not in source: {bad}")
                    continue
                opts.append(o)
            out["test"] = {**t, "options": opts, "needed_by": t.get("needed_by") if needed_ok else None, "source_id": sid}
            if not needed_ok:
                reject("test.needed_by", t.get("needed_by"), "date not in source")
    for it in raw.get("untrusted_rows") or []:
        row = rows.get(it.get("source_id"))
        if not row:
            reject("untrusted_rows", it, "unknown report id")
        elif not (contains(row.get("measurement_definition") or "", it.get("quote", "")) or contains(q, it.get("quote", ""))):
            reject("untrusted_rows", it, "quote not in the row's measurement definition or the question")
        else:
            out["untrusted_rows"].append(it)
    for it in raw.get("limit_conditions") or []:
        lim = limits.get(it.get("limit_id"))
        if not lim:
            reject("limit_conditions", it, "unknown limit id")
        elif not contains(lim["reason"], it.get("quote", "")):
            reject("limit_conditions", it, "quote not in limit reason")
        elif it["kind"] == "indivisible" and it.get("block_usd") is not None and not (
                number_supported(it["block_usd"], lim["reason"]) or it["block_usd"] == lim["max_spend_usd"]):
            reject("limit_conditions", it, "block amount not in limit")
        else:
            out["limit_conditions"].append(it)
    for it in raw.get("governing_limits") or []:
        lim = limits.get(it.get("limit_id"))
        if not lim or lim["scope_id"] != it.get("scope_id") or lim["ad_id"] != it.get("ad_id"):
            reject("governing_limits", it, "limit does not belong to that scope and ad")
        elif not (contains(lim["reason"], it.get("quote", "")) or any(contains(l["reason"], it.get("quote", "")) for l in limits.values())
                  or contains(q, it.get("quote", ""))):
            reject("governing_limits", it, "quote not traceable")
        elif lim["effective_on"] > req["as_of"]:
            reject("governing_limits", it, "limit not in effect at as_of")
        else:
            out["governing_limits"].append(it)
    for it in raw.get("inspect_creative") or []:
        if it.get("ad_id") in ad_ids:
            out["inspect_creative"].append(it)
        else:
            reject("inspect_creative", it, "unknown ad id")
    return out, rejected


def validate_checks(raw: dict, inspections: dict, ev: dict) -> tuple[list[dict], list[dict]]:
    ads = {a["ad_id"]: a for a in ev["ads"]}
    ok, rejected = [], []
    for c in (raw or {}).get("checks") or []:
        ad = c.get("ad_id")
        src = json.dumps(inspections.get(ad, {}), ensure_ascii=False) + " " + (ads.get(ad, {}).get("ad_copy") or "") \
            + " " + (ads.get(ad, {}).get("cta") or "")
        if ad not in inspections:
            rejected.append({"field": "creative_checks", "item": c, "why": "ad was not inspected"})
        elif c.get("complies") is not None and not (contains(src, c.get("evidence", ""))
                                                     or contains_pieces(src, c.get("evidence", ""))):
            rejected.append({"field": "creative_checks", "item": c, "why": "evidence not verbatim in media description or copy"})
        else:
            ok.append(c)
    return ok, rejected


# ---------------------------------------------------------------- fallback
CREATIVE_WORDS = re.compile(r"artwork|cover|opening shot|visible|in the cut|hero|must show|frame|thumbnail|finish", re.I)
UNTRUSTED_WORDS = re.compile(r"placeholder|dashboard export|incomplete|reconciliation pending|still open", re.I)


def fallback_judgements(ev: dict) -> dict:
    """Deterministic, conservative stand-in when the model is unavailable."""
    j = {"outcome_values": [], "incentives": [], "min_outcomes": None, "caps": [], "selection": None, "test": None,
         "untrusted_rows": [], "limit_conditions": [], "governing_limits": [], "creative_checks": [], "inspect_creative": [],
         "question_creative_requirement": question_creative_requirement(ev["request"]["question"]),
         "secondary_bound": question_secondary_bound(ev["request"]["question"]),
         "test": question_test_price(ev["request"]["question"], None),
         "selection": question_projection(ev["request"], None),
         "booking_options": question_booking_options(ev["request"]["question"])}
    for o in ev["outcomes"]:
        md = o.get("measurement_definition") or ""
        m = UNTRUSTED_WORDS.search(md)
        if m and o["count"] is not None:
            j["untrusted_rows"].append({"source_id": o["report_id"], "reason": "fallback keyword", "quote": m.group(0)})
    for l in ev["limits"]:
        if re.search(r"no partial placement|indivisible", l["reason"], re.I):
            j["limit_conditions"].append({"limit_id": l["limit_id"], "kind": "indivisible", "block_usd": l["max_spend_usd"],
                                          "quote": "No partial placement"})
        elif CREATIVE_WORDS.search(l["reason"]):
            j["limit_conditions"].append({"limit_id": l["limit_id"], "kind": "creative_requirement",
                                          "requirement": l["reason"], "quote": l["reason"][:60]})
    return j


# ---------------------------------------------------------------- runner
def run_card(llm: LLM, ev: dict, tools, tracer, escalate_llm: LLM | None = None) -> tuple[dict, dict]:
    """Returns (validated judgements, meta). meta records fallback use and rejections."""
    case_id = ev["request"]["case_id"]
    ctx = card_context(ev)
    prompt = "Evidence for this request (JSON):\n" + json.dumps(ctx, ensure_ascii=False, separators=(",", ":")) + \
             "\n\nReturn the decision card JSON."
    r = llm.call(purpose="decision_card", system=SYSTEM, prompt=prompt, schema=CARD_SCHEMA, case_id=case_id, tracer=tracer)
    if not r["ok"]:
        j = fallback_judgements(ev)
        tracer.log("decision_card", status="fallback", reason=r["error"], judgements=j)
        return j, {"fallback": True, "reason": r["error"], "rejected": []}
    judg, rejected = validate(r["data"], ev)
    # a creative requirement stated in the request: every candidate ad is checked against the quoted text
    qr = question_creative_requirement(ev["request"]["question"])
    judg["question_creative_requirement"] = qr
    judg["secondary_bound"] = question_secondary_bound(ev["request"]["question"])
    judg["test"] = question_test_price(ev["request"]["question"], judg.get("test"))
    judg["selection"] = question_projection(ev["request"], judg.get("selection"))
    judg["booking_options"] = question_booking_options(ev["request"]["question"])
    if qr:
        judg["inspect_creative"] = [i for i in judg["inspect_creative"] if i.get("limit_id")] + [
            {"ad_id": a, "limit_id": None, "requirement": qr["requirement"], "kind": "variant"} for a in candidate_ads(ev)]
    # every accepted creative requirement gets an inspection request for its ad
    lim_ad = {l["limit_id"]: l["ad_id"] for l in ev["limits"]}
    have = {(i["ad_id"], i.get("limit_id")) for i in judg["inspect_creative"]}
    for c in judg["limit_conditions"]:
        if c["kind"] == "creative_requirement" and (lim_ad[c["limit_id"]], c["limit_id"]) not in have:
            judg["inspect_creative"].append({"ad_id": lim_ad[c["limit_id"]], "limit_id": c["limit_id"],
                                             "requirement": c.get("requirement") or c["quote"]})
    tracer.log("decision_card", status="ok", raw=r["data"], accepted=judg, rejected=rejected)
    # creative compliance round (at most one extra round)
    if judg["inspect_creative"]:
        inspections = {}
        for it in judg["inspect_creative"]:
            if it["ad_id"] not in inspections:
                inspections[it["ad_id"]] = tools.inspect_creative(it["ad_id"])
        ads = {a["ad_id"]: a for a in ev["ads"]}
        dl_ad = {d["delivery_id"]: (d["ad_id"], d["scope_id"]) for d in ev["deliveries"]}
        played = played_windows(ev)
        def creative_payload(items):
            ids = {i["ad_id"] for i in items}
            return {"requirements": [{k: v for k, v in i.items() if k != "kind"} for i in items],
                    "creatives": {a: {"ad_copy": ads.get(a, {}).get("ad_copy"), "cta": ads.get(a, {}).get("cta"),
                                      "media": {k: v for k, v in ins.items() if k not in ("sha256", "cache_hit")},
                                      "played_windows_from_segment_reports": [
                                          {"delivery_id": did, "scope_id": w["scope_id"],
                                           "from": f"{w['start_ms'] // 60000:02d}:{(w['start_ms'] // 1000) % 60:02d}",
                                           "to": f"{w['end_ms'] // 60000:02d}:{(w['end_ms'] // 1000) % 60:02d}"}
                                          for did, w in sorted(played.get(a, {}).items())] or None}
                                  for a, ins in inspections.items() if a in ids}}

        # placement-limit requirements: does the served media meet the condition (visual compliance)
        # request-level "shipped creative to use X": is this ad the named variant (version selection)
        groups = [("creative_check", CHECK_SYSTEM, [i for i in judg["inspect_creative"] if i.get("kind") != "variant"]),
                  ("creative_variant_check", VARIANT_SYSTEM, [i for i in judg["inspect_creative"] if i.get("kind") == "variant"])]
        all_checks = []
        for purpose, system, items in groups:
            if not items:
                continue
            r2 = llm.call(purpose=purpose, system=system,
                          prompt="Check these creatives (JSON):\n" + json.dumps(creative_payload(items), ensure_ascii=False,
                                                                                separators=(",", ":")),
                          schema=CHECK_SCHEMA, case_id=case_id, tracer=tracer)
            if r2["ok"]:
                checks, rej2 = validate_checks(r2["data"], inspections, ev)
                if purpose == "creative_variant_check":  # these checks answer the request-level requirement
                    checks = [{**c, "limit_id": None, "kind": "variant"} for c in checks]
                all_checks += checks
                rejected += rej2
                tracer.log("creative_check", status="ok", check_type=purpose, raw=r2["data"], accepted=checks, rejected=rej2)
            else:
                tracer.log("creative_check", status="failed", check_type=purpose, reason=r2["error"])
        judg["creative_checks"] = all_checks
        if escalate_llm is not None and all_checks:
            judg["creative_checks"] = escalate_checks(escalate_llm, ev, tools, judg, all_checks, played, tracer)
    return judg, {"fallback": False, "rejected": rejected}


def played_windows(ev: dict) -> dict:
    """{ad_id: {delivery_id: {scope_id, start_ms, end_ms}}} from the video segment reports."""
    dl_ad = {d["delivery_id"]: (d["ad_id"], d["scope_id"]) for d in ev["deliveries"]}
    played = {}
    for sg in ev["video_segments"]:
        ad, sc = dl_ad.get(sg["delivery_id"], (None, None))
        w = played.setdefault(ad, {}).setdefault(sg["delivery_id"], {"scope_id": sc, "start_ms": sg["segment_start_ms"],
                                                                       "end_ms": sg["segment_end_ms"]})
        w["start_ms"] = min(w["start_ms"], sg["segment_start_ms"])
        w["end_ms"] = max(w["end_ms"], sg["segment_end_ms"])
    return played


DECISIVE_NOTE = [
    "The first checker answered no, and that answer alone keeps this ad from being funded, so check it against the "
    "media yourself.",
    "If the requirement clears a specific render of the asset for the next placement (for example a stated crop such as "
    "the top part of the image), judge that render: required content must be inside it and excluded content outside it.",
    "'Caption' means the ad copy that runs with the asset unless the requirement says on-screen or on-image text.",
]


def escalate_checks(llm: LLM, ev: dict, tools, judg: dict, checks: list[dict], played: dict, tracer,
                    force: set | None = None) -> list[dict]:
    """Re-check each undecided creative check once with a stronger model looking at the played frames.
    `force` names (ad_id, limit_id) checks to re-check although decided: a negative verdict that alone blocks funding.
    A decided answer replaces the first check; anything else keeps the conservative hold (not fundable)."""
    inspector = getattr(tools, "media_inspector", None)
    if inspector is None:
        return checks
    ads = {a["ad_id"]: a for a in ev["ads"]}
    lim_scope = {l["limit_id"]: l["scope_id"] for l in ev["limits"]}
    reqs = {(i["ad_id"], i.get("limit_id")): i.get("requirement") for i in judg["inspect_creative"]}
    out = []
    for c in checks:
        decisive = force is not None and (c["ad_id"], c.get("limit_id")) in force and c.get("complies") is False \
            and not c.get("source", "").startswith("escalation")
        if force is not None and not decisive:
            out.append(c)
            continue
        why = "decisive negative verdict" if decisive else undecided(c)
        if not why:
            out.append(c)
            continue
        ad = ads.get(c["ad_id"], {})
        rels = [x.strip() for x in (ad.get("media_path") or "").splitlines() if x.strip()]
        files, lines, shas, window = [], [], [], None
        for rel in rels:
            path = inspector.ds.media_path(rel).resolve()
            if not path.exists():
                continue
            sha = file_sha(path)
            shas.append(sha)
            if path.suffix.lower() in (".mp4", ".mov", ".webm"):
                sheets, _dur = inspector._contact_sheets(path, sha)
                wins = [w for w in played.get(c["ad_id"], {}).values() if w["scope_id"] == lim_scope.get(c.get("limit_id"))] \
                    or list(played.get(c["ad_id"], {}).values())
                lo = min((w["start_ms"] // 1000 for w in wins), default=0)
                hi = max(((w["end_ms"] + 999) // 1000 for w in wins), default=9 * len(sheets) - 1)
                window = (lo, hi)
                for i, sh in enumerate(sheets):
                    if 9 * i + 8 >= lo and 9 * i <= hi:
                        files.append(sh)
                        lines.append(f"Sheet {Path(sh).name}: {sh} — cells are seconds {9 * i} to {9 * i + 8} "
                                     f"(cell k, counted from 0, is second {9 * i}+k).")
            else:
                files.append(str(path))
                lines.append(f"Image: {path}")
        if not files:
            out.append(c)
            tracer.log("creative_escalation", ad_id=c["ad_id"], limit_id=c.get("limit_id"), trigger=why,
                       status="skipped", reason="no media files to inspect")
            continue
        head = [f"Requirement ({c.get('limit_id')}): {reqs.get((c['ad_id'], c.get('limit_id'))) or ''}",
                f"Ad {c['ad_id']} copy: {ad.get('ad_copy') or ''}"]
        if c.get("kind") == "variant":
            head += [f"Media file: {', '.join(rels)}",
                     "This requirement names which creative variant may ship. Decide whether this ad is that variant, "
                     "using its copy, media file and frames together; do not require frames to spell out message words."]
        if window:
            head.append(f"Seconds that actually played in this placement: {_mmss(window[0])} to {_mmss(window[1])}.")
        if decisive:
            head += DECISIVE_NOTE
        prompt = "\n".join(head + lines + ["Open every file, then return the JSON verdict."])
        key_prompt = "\n".join(head + [f"files: {', '.join(shas)}", f"sheets: {', '.join(Path(f).name for f in files)}"])
        r = llm.call(purpose="creative_escalation", system=ESCALATE_SYSTEM, prompt=prompt, schema=ESCALATE_SCHEMA,
                     read_dirs=sorted({str(Path(f).parent) for f in files}), case_id=ev["request"]["case_id"],
                     tracer=tracer, file_hashes=shas, key_prompt=key_prompt)
        verdict = r["data"] if r["ok"] else None
        accepted = False
        if verdict and verdict.get("complies") is not None:
            t = _secs(verdict.get("frame_time"))
            accepted = window is None or (t is not None and window[0] - 1 <= t <= window[1] + 1)
        tracer.log("creative_escalation", ad_id=c["ad_id"], limit_id=c.get("limit_id"), trigger=why, model=llm.model,
                   window=[_mmss(x) for x in window] if window else None, files=[Path(f).name for f in files],
                   verdict=verdict, error=None if r["ok"] else r["error"],
                   status="accepted" if accepted else "kept_hold")
        if accepted:
            out.append({"ad_id": c["ad_id"], "limit_id": c.get("limit_id"), "complies": verdict["complies"],
                        **({"kind": "variant"} if c.get("kind") == "variant" else {}),
                        "evidence": verdict["observation"], "reason": verdict["reason"],
                        "window_checked": verdict.get("frame_time"), "source": f"escalation:{llm.model}:frames",
                        "first_check": {k: c.get(k) for k in ("complies", "reason")}})
        else:
            out.append({**c, "complies": None, "escalated": True})
    return out
