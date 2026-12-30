"""Model call 2: the writer, with a numeric traceability check and template fallback.

Any number in the writer's text must appear in the material it was given. On a
violation the writer is retried once with the offending numbers listed; if it still
fails, offending items are dropped and the rationale falls back to a template built
from computed values.
"""
from __future__ import annotations

import json
import re

from .core import nice_date
from .data import CODE_DIR
from .llm import LLM

SYSTEM = (CODE_DIR / "prompts" / "writer.md").read_text(encoding="utf-8")

S = {"type": "string"}
SN = {"type": ["string", "null"]}
SA = {"type": "array", "items": S}

WRITER_SCHEMA = {
    "type": "object",
    "properties": {
        "creative_recommendations": {"type": "array", "items": {"type": "object", "properties": {
            "ad_variant_id": SN, "element": S, "reference": SN, "proposed_change": S, "reason": S, "source_id": SN},
            "required": ["ad_variant_id", "element", "proposed_change", "reason"]}},
        "analyzed_findings": {"type": "array", "items": {"type": "object", "properties": {
            "comparison_id": S, "varied": SA, "held_fixed": SA, "finding": S},
            "required": ["comparison_id", "varied", "held_fixed", "finding"]}},
        "proposed_test": {"type": ["object", "null"], "properties": {
            "arms": SA, "varied": SA, "held_fixed": SA, "decision_rule": S},
            "required": ["arms", "varied", "held_fixed", "decision_rule"]},
        "rationale": S,
    },
    "required": ["creative_recommendations", "analyzed_findings", "proposed_test", "rationale"],
}

NUM_RE = re.compile(r"\d[\d,]*(?:\.\d+)?")


def _nums(text: str) -> set[str]:
    out = set()
    for m in NUM_RE.findall(text or ""):
        v = m.replace(",", "")
        try:
            f = float(v)
        except ValueError:
            continue
        out.add(f"{f:.2f}")
    return out


def allowed_numbers(material: str) -> set[str]:
    nums = _nums(material)
    # zero-padded time parts (00:03) and plain small ordinals used in prose ("two arms") are covered
    # by the material; we additionally allow 0-2 for phrasing like "one of 2 arms".
    nums |= {f"{i:.2f}" for i in range(0, 3)}
    return nums


def number_violations(texts: list[str], allowed: set[str]) -> list[str]:
    bad = []
    for t in texts:
        for n in _nums(t):
            if n not in allowed:
                bad.append(n.rstrip("0").rstrip("."))
    return sorted(set(bad))


def ad_scoped_allowed(material: dict, ad_id: str | None, base_allowed: set[str]) -> set[str]:
    """Numbers a creative recommendation about one ad may use: that ad's own rows, segments, creative and
    comparisons, plus request-level figures. A recommendation with no ad (a new idea) uses the whole material."""
    if not ad_id:
        return base_allowed
    scoped = {
        "request": material["request"], "test": material["test_feasibility"],
        "judgements": material["judgements_applied"], "peers": material["peer_ads"],
        "pairs": [p for p in material["plan"]["evaluated"] if p["ad_id"] == ad_id],
        "allocations": [a for a in material["plan"]["allocations"] if a["ad_id"] == ad_id],
        "video": [v for v in material["video_segments"] if v.get("ad_id") == ad_id],
        "creative": material["creatives"].get(ad_id),
        "comparisons": [c for c in material["completed_comparisons"] if any(ad_id in a["ad_ids"] for a in c["arms"])],
    }
    return allowed_numbers(json.dumps(scoped, ensure_ascii=False))


def rec_texts(c: dict) -> list[str]:
    return [c.get("element", ""), c.get("reference") or "", c.get("proposed_change", ""), c.get("reason", "")]


# ---------------------------------------------------------------- context
def writer_material(ev: dict, plan: dict, judg: dict, media: dict) -> dict:
    req = ev["request"]
    ads = {a["ad_id"]: a for a in ev["ads"]}
    pairs = []
    for p in plan["pairs"]:
        pairs.append({
            "ad_id": p["ad_id"], "scope_id": p["scope_id"], "region": p["region"],
            "spend_usd": round(p["spend_c"] / 100, 2), "qualifying_outcomes": p["outcomes"],
            "outcome_status": p["outcome_status"], "cost_per_outcome": p["cpo"], "net_value": p["net_value"],
            "outcomes_per_100_usd_spend": p.get("outcomes_per_100usd"),
            "other_reported_events_not_the_success_event": {k: v["count"] for k, v in (p.get("other_events") or {}).items()} or None,
            "net_per_dollar": p["net_per_dollar"], "value_per_outcome": p["value_per_outcome"],
            "secondary": {"numerator": p["sec_num"], "denominator": p["sec_den"], "rate_pct": p["sec_rate"],
                          "status": p["sec_status"], "meets_limit": p["meets_limit"],
                          "expected_on": p.get("sec_settles_on"),
                          "arrives_after_decision_deadline": p.get("sec_arrives_after_deadline")},
            "projected_outcomes_for_booking": p.get("projected_outcomes"),
            "funded_usd": round(p.get("allocated_c", 0) / 100, 2) or None,
            "not_funded_because": p["why_not"] or p.get("skip_reason"),
            "rank": p.get("rank"), "sensitivity": p.get("sensitivity"),
            "governing_limit": None if not p["limit"] else {"limit_id": p["limit"]["limit_id"],
                                                             "max_spend_usd": p["limit"]["max_spend_usd"],
                                                             "reason": p["limit"]["reason"]},
            "creative_requirement": p.get("creative_requirement")})
        if p.get("creative_media_verdict"):  # the frame re-check decided this requirement; it overrides any text description
            pairs[-1]["creative_requirement_final_check_on_the_media"] = {
                **p["creative_media_verdict"],
                "note": "Final verdict from viewing the served frames or image. Where the media description says "
                        "otherwise, the description is superseded: state only this verdict, do not report a conflict."}
        if "projected_display" in p:  # only requests that rank on a projection carry these
            pairs[-1].update(projected_whole_outcomes_for_booking=p["projected_display"],
                             projected_net_value_for_booking=p.get("projected_net"),
                             incentive_per_outcome=p.get("incentive_per_outcome"))
    rel_ads = sorted({p["ad_id"] for p in plan["pairs"]} | {a for c in plan["comparisons"] for arm in c["arms"] for a in arm["ad_ids"]})
    creatives = {}
    for a in rel_ads:
        ad = ads.get(a, {})
        m = media.get(a) or {}
        creatives[a] = {"ad_copy": ad.get("ad_copy"), "cta": ad.get("cta"), "media_path": ad.get("media_path") or None,
                        "description": {k: m.get(k) for k in ("kind", "summary", "visible_text", "opening", "timeline",
                                                             "first_appearance", "product_details") if m.get(k)} or None}
    peers = [{"ad_id": pa["ad_id"], "brand": pa["brand"], "ad_copy": pa["ad_copy"], "cta": pa["cta"],
              "deliveries": [{"region": d.get("region"), "audience": d.get("audience"), "spend_usd": d["spend_usd"],
                              "outcomes": [{"event": o["event"], "count": o["count"],
                                            "definition": o["measurement_definition"]} for o in d.get("outcomes", [])]}
                             for d in pa.get("deliveries", [])]} for pa in ev["peers"]]
    return {
        "request": {k: req[k] for k in ("case_id", "question", "as_of", "decision_deadline", "budget_usd", "objective",
                                         "success_event", "secondary_metric", "secondary_operator", "secondary_limit_pct")},
        "plan": {"allocations": plan["allocations"], "allocated_usd": plan["allocated_usd"],
                 "unallocated_usd": plan["unallocated_usd"], "historical_pooled_figures_for_funded_pairs": plan.get("funded_totals") and {
                     "note": "Sums of past delivery results for the funded pairs. Not a projection for the new booking.",
                     **plan["funded_totals"]},
                 "evaluated": pairs, "ineligible_scopes_not_fundable": plan.get("ineligible") or [],
                 **({"fixed_booking_options_evaluated": plan["booking"]} if plan.get("booking") else {})},
        "completed_comparisons": [{"comparison_id": c["comparison_id"], "arms": [
            {k: arm[k] for k in ("arm_id", "ad_ids", "scope_ids", "delivery_ids", "spend_usd", "outcomes", "outcome_status",
                                 "cpo", "net_value", "sec_num", "sec_den", "sec_rate", "sec_status", "meets_limit",
                                 "changed_element", "held_fixed", "assignment_method")} for arm in c["arms"]]}
            for c in plan["comparisons"]],
        "video_segments": plan["video"],
        "test_feasibility": plan["test"],
        "judgements_applied": {k: judg.get(k) for k in ("outcome_values", "incentives", "min_outcomes", "caps", "selection",
                                                         "untrusted_rows", "limit_conditions", "creative_checks") if judg.get(k)},
        "creatives": creatives,
        "peer_ads": peers,
    }


# ---------------------------------------------------------------- templates
def template_rationale(plan: dict, req: dict) -> str:
    funded = [p for p in plan["pairs"] if p.get("allocated_c")]
    obj = req["objective"]
    parts = []
    for p in funded:
        if obj == "cost_per_outcome":
            m = f"${p['cpo']} per outcome"
        elif obj == "net_value":
            m = f"${p['net_value']} net"
        else:
            m = f"{p['outcomes']} confirmed outcomes"
        parts.append(f"Fund {p['ad_id']} in {p['region']} with ${round(p['allocated_c'] / 100, 2):g} ({m}, "
                     f"{req['secondary_metric']} {p['sec_rate']}% against the {req['secondary_operator']} "
                     f"{float(req['secondary_limit_pct']):g}% limit).")
    if not funded:
        parts.append("Hold the budget: no eligible ad and placement has a settled result that meets the secondary limit.")
    blocked = [p for p in plan["pairs"] if p["why_not"] and p["outcome_status"] == "confirmed"]
    if blocked:
        b = blocked[0]
        parts.append(f"{b['ad_id']} in {b['region']} is not funded: {b['why_not'][0]}.")
    parts.append(f"${plan['unallocated_usd']} stays unallocated.")
    return " ".join(parts)


def template_findings(plan: dict, req: dict) -> list[dict]:
    out = []
    for c in plan["comparisons"]:
        bits = []
        for arm in c["arms"]:
            prim = f"${arm['cpo']} per outcome" if arm["cpo"] is not None else f"{arm['outcomes']} outcomes"
            sec = f"{arm['sec_rate']}%" if arm["sec_rate"] is not None else arm["sec_status"]
            bits.append(f"{arm['arm_id']} spent ${arm['spend_usd']} for {arm['outcomes']} outcomes ({prim}); "
                        f"{req['secondary_metric']} {sec}" + ("" if arm["meets_limit"] is None else
                                                              (" meets the limit" if arm["meets_limit"] else " misses the limit")))
        out.append({"comparison_id": c["comparison_id"], "varied": [c["arms"][-1]["changed_element"][:160]],
                    "held_fixed": [c["arms"][0]["held_fixed"][:160]], "finding": ". ".join(bits) + "."})
    return out


# ---------------------------------------------------------------- runner
def run_writer(llm: LLM, ev: dict, plan: dict, judg: dict, media: dict, tracer) -> tuple[dict, dict]:
    req = ev["request"]
    material = writer_material(ev, plan, judg, media)
    mtext = json.dumps(material, ensure_ascii=False, separators=(",", ":"))
    allowed = allowed_numbers(mtext)
    known_ids = set(re.findall(r"[a-z][a-z-]*_\d+", mtext))
    prompt = "Material (JSON):\n" + mtext + "\n\nWrite the plan text as JSON."
    meta = {"fallback": False, "retried": False, "violations": [], "dropped": []}
    data = None
    for attempt in (1, 2):
        r = llm.call(purpose="writer" if attempt == 1 else "writer_retry", system=SYSTEM, prompt=prompt,
                     schema=WRITER_SCHEMA, case_id=req["case_id"], tracer=tracer)
        if not r["ok"]:
            meta.update(fallback=True, reason=r["error"])
            break
        data = r["data"]
        texts = [data.get("rationale", "")]
        scoped_bad = []
        for c in data.get("creative_recommendations") or []:
            texts += rec_texts(c)
            sb = number_violations(rec_texts(c), ad_scoped_allowed(material, c.get("ad_variant_id"), allowed))
            if sb:
                scoped_bad.append(f"{', '.join(sb)} in the recommendation for {c.get('ad_variant_id')} "
                                  f"(not in that ad's own records)")
        for f in data.get("analyzed_findings") or []:
            texts += [f.get("finding", ""), " ".join(f.get("varied") or []), " ".join(f.get("held_fixed") or [])]
        if data.get("proposed_test"):
            t = data["proposed_test"]
            texts += [t.get("decision_rule", ""), " ".join(t.get("arms") or []), " ".join(t.get("varied") or []),
                      " ".join(t.get("held_fixed") or [])]
        bad = number_violations(texts, allowed)
        # a priced test in the request must be answered with a proposed test, even when it does not fit
        missing_test = bool((plan.get("test") or {}).get("options")) and not data.get("proposed_test")
        if not bad and not scoped_bad and not missing_test:
            break
        meta["violations"].append(bad + scoped_bad + (["priced test not proposed"] if missing_test else []))
        if attempt == 1:
            meta["retried"] = True
            msg = []
            if bad:
                msg.append("numbers that are not in the material: " + ", ".join(bad))
            if scoped_bad:
                msg.append("numbers attributed to the wrong ad: " + "; ".join(scoped_bad))
            fix = []
            if msg:
                fix.append("Your previous answer used " + " and ".join(msg) + ". Rewrite using only numbers that appear "
                           "in the material, each tied to the record it comes from.")
            if missing_test:
                fix.append("The request prices a test, so proposed_test must not be null: propose that test, and say in "
                           "its decision_rule whether the computed feasibility shows it fits the budget.")
            prompt = "Material (JSON):\n" + mtext + "\n\n" + " ".join(fix) + " Write the plan text as JSON."
    if data is None:
        data = {"creative_recommendations": [], "analyzed_findings": [], "proposed_test": None, "rationale": ""}
        meta["fallback"] = True
    # final enforcement: drop items that still carry untraceable numbers or unknown ids
    if number_violations([data.get("rationale", "")], allowed) or not data.get("rationale"):
        meta["dropped"].append("rationale")
        data["rationale"] = template_rationale(plan, req)
    recs = []
    for c in data.get("creative_recommendations") or []:
        t = rec_texts(c)
        if number_violations(t, ad_scoped_allowed(material, c.get("ad_variant_id"), allowed)) or (c.get("source_id") and c["source_id"] not in known_ids) or \
                (c.get("ad_variant_id") and c["ad_variant_id"] not in known_ids):
            meta["dropped"].append({"creative_recommendation": c})
            continue
        recs.append(c)
    data["creative_recommendations"] = recs
    comp_ids = {c["comparison_id"] for c in plan["comparisons"]}
    finds = []
    for f in data.get("analyzed_findings") or []:
        if f.get("comparison_id") not in comp_ids or number_violations([f.get("finding", "")], allowed):
            meta["dropped"].append({"analyzed_finding": f.get("comparison_id")})
            continue
        finds.append(f)
    have = {f["comparison_id"] for f in finds}
    finds += [f for f in template_findings(plan, req) if f["comparison_id"] not in have]
    data["analyzed_findings"] = finds
    t = data.get("proposed_test")
    if t and number_violations([t.get("decision_rule", "")] + (t.get("arms") or []), allowed):
        meta["dropped"].append("proposed_test")
        data["proposed_test"] = None
    tracer.log("writer", **meta)
    return data, meta
