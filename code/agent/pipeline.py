"""One case end to end: tools -> decision card -> core -> writer -> output row + trace."""
from __future__ import annotations

import json
import re
import traceback
from dataclasses import dataclass
from pathlib import Path

from .core import compute_plan, gather_evidence, decision_metrics, allocations_json, Rules, DEFAULT_RULES
from .data import Dataset
from .decision_card import escalate_checks, played_windows, run_card, fallback_judgements
from .llm import LLM
from .media import MediaInspector
from .tools import Tools
from .trace import Tracer
from .writer import run_writer, template_rationale, template_findings

OUTPUT_COLUMNS = ["case_id", "allocations_json", "unallocated_budget_usd", "decision_metrics_json",
                  "creative_recommendations_json", "comparisons_json", "evidence_refs_json", "rationale"]


@dataclass
class Config:
    ds: Dataset
    llm: LLM | None
    media: MediaInspector | None
    trace_dir: Path | None
    rules: Rules = DEFAULT_RULES
    use_model: bool = True
    llm_escalate: LLM | None = None  # stronger model for undecided creative checks (one re-check on frames)


def cj(obj) -> str:
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


def build_comparisons(plan: dict, written: dict, req: dict) -> list[dict]:
    out = []
    finds = {f["comparison_id"]: f for f in written.get("analyzed_findings") or []}
    for c in plan["comparisons"]:
        f = finds.get(c["comparison_id"], {})
        arm_results = []
        for arm in c["arms"]:
            prim = arm["cpo"] if req["objective"] == "cost_per_outcome" else (
                arm["net_value"] if req["objective"] == "net_value" else arm["outcomes"])
            arm_results.append({"arm_id": arm["arm_id"], "ad_ids": arm["ad_ids"], "delivery_ids": arm["delivery_ids"],
                                "spend_usd": arm["spend_usd"], "qualifying_outcomes": arm["outcomes"],
                                "primary": {"name": req["objective"], "value": prim, "status": arm["outcome_status"]},
                                "secondary": {"name": req["secondary_metric"], "value": arm["sec_rate"],
                                              "numerator": arm["sec_num"], "denominator": arm["sec_den"],
                                              "status": arm["sec_status"], "meets_limit": arm["meets_limit"]}})
        out.append({"status": "analyzed", "comparison_id": c["comparison_id"], "arms": [a["arm_id"] for a in c["arms"]],
                    "varied": f.get("varied") or [], "held_fixed": f.get("held_fixed") or [],
                    "finding": f.get("finding") or "", "arm_results": arm_results})
    t = written.get("proposed_test")
    test = plan.get("test")
    if t:
        p = {"status": "proposed", "comparison_id": None, "arms": t.get("arms") or [], "varied": t.get("varied") or [],
             "held_fixed": t.get("held_fixed") or [], "decision_rule": t.get("decision_rule") or ""}
        if test:
            for k in ("estimated_cost_usd", "available_for_test_usd", "fits_budget"):
                if test.get(k) is not None:
                    p[k] = test[k]
            if test.get("needed_by") and "fits_deadline" in test:
                p["fits_deadline"] = test["fits_deadline"]
            if test.get("shortfall_usd"):
                p["shortfall_usd"] = test["shortfall_usd"]
                p["affordable_per_arm_usd"] = test.get("affordable_per_arm_usd")
            if len(test["options"]) > 1 or any(o.get("result_date") for o in test["options"]):
                p["test_options"] = [{k: v for k, v in o.items() if v is not None} for o in test["options"]]
                p["chosen_option"] = test.get("chosen")
        out.append(p)
    return out


def build_evidence_refs(plan: dict, written: dict, ev: dict) -> list[dict]:
    refs = list(plan["evidence_refs"])
    seen = {r["source_id"] for r in refs}
    ads = {a["ad_id"]: a for a in ev["ads"]}
    segs = {s["segment_report_id"]: s for v in plan["video"] for s in v["segments"]}
    for c in written.get("creative_recommendations") or []:
        sid = c.get("source_id")
        if not sid or sid in seen:
            continue
        if sid in ads:
            refs.append({"source_id": sid, "detail": f"Creative for {sid}: {ads[sid].get('media_path') or 'text only'}; "
                                                     f"copy “{(ads[sid].get('ad_copy') or '')[:120]}”."})
        elif sid in segs:
            s = segs[sid]
            refs.append({"source_id": sid, "detail": f"Segment {s['window']}: {s['cta_clicks']} CTA clicks from "
                                                     f"{s['playbacks_at_start']} playbacks at start."})
        else:
            refs.append({"source_id": sid, "detail": (c.get("reason") or "")[:200]})
        seen.add(sid)
    return refs


def cite_mentioned(refs: list[dict], texts: list[str], ev: dict, plan: dict) -> list[dict]:
    """Add an evidence ref for every delivery or report the written text names but the refs do not yet cite."""
    seen = {r["source_id"] for r in refs}
    dels = {d["delivery_id"]: d for d in ev["deliveries"]}
    reps = {r["report_id"]: r for r in ev["outcomes"] + ev["secondary"]}
    scopes = {s["scope_id"]: s for s in ev["scopes"]}
    alltext = " ".join(t or "" for t in texts)
    # a named scope (eligible or not) or a named peer ad: cite its visible deliveries
    named_scopes = set(re.findall(r"\bscope_\d+\b", alltext))
    named_ads = set(re.findall(r"\bad_\d+\b", alltext))
    for d in ev["deliveries"]:
        if d["scope_id"] in named_scopes and d["delivery_id"] not in seen:
            texts = list(texts) + [d["delivery_id"]]
    for pa in ev["peers"]:
        if pa["ad_id"] in named_ads:
            for d in pa.get("deliveries", []):
                if d["delivery_id"] not in seen:
                    outs = ", ".join(f"{o['event']} {o['count']}" for o in d.get("outcomes", []) if o.get("count") is not None)
                    refs.append({"source_id": d["delivery_id"],
                                 "detail": f"Peer {pa['ad_id']} ({pa.get('brand')}) in {d.get('region')}, audience "
                                           f"{d.get('audience')}, on {d['delivery_date']}: ${d['spend_usd']:g} spent"
                                           f"{'; ' + outs if outs else ''}. Peer evidence, not a benchmark for funding."})
                    seen.add(d["delivery_id"])
    for t in texts:
        for sid in re.findall(r"\b(?:delivery|outcome-report|secondary-report)_\d+\b", t or ""):
            if sid in seen:
                continue
            if sid in dels:
                d = dels[sid]
                sc = scopes.get(d["scope_id"], {})
                refs.append({"source_id": sid, "detail": f"{d['ad_id']} in {sc.get('region')} ({d['scope_id']}"
                                                         f"{', not eligible' if sc.get('eligible') != 1 else ''}) on "
                                                         f"{d['delivery_date']}: ${d['spend_usd']:g} spent."})
            elif sid in reps:
                r = reps[sid]
                val = r.get("count") if "count" in r else f"{r.get('numerator')} of {r.get('denominator')}"
                refs.append({"source_id": sid, "detail": f"{r.get('event') or r.get('metric')} for {r['delivery_id']}: "
                                                         f"{val}, reported {r['reported_on']}."})
            else:
                continue
            seen.add(sid)
    return refs


def run_case(case_id: str, cfg: Config) -> dict:
    req = cfg.ds.all_requests()[case_id]
    tracer = Tracer(case_id, cfg.trace_dir)
    tracer.log("case_start", as_of=req["as_of"], objective=req["objective"], rules=cfg.rules.name,
               model_enabled=bool(cfg.use_model and cfg.llm and cfg.llm.enabled))
    try:
        tools = Tools(cfg.ds, tracer, as_of=req["as_of"], enforce_cutoff=cfg.rules.enforce_cutoff,
                      media_inspector=cfg.media)
        ev = gather_evidence(tools, case_id)
        if cfg.use_model and cfg.llm is not None:
            judg, card_meta = run_card(cfg.llm, ev, tools, tracer, escalate_llm=cfg.llm_escalate)
        else:
            judg, card_meta = fallback_judgements(ev), {"fallback": True, "reason": "model disabled", "rejected": []}
            tracer.log("decision_card", status="fallback", reason="model disabled", judgements=judg)
        plan = compute_plan(ev, judg, cfg.rules)
        if cfg.use_model and cfg.llm_escalate is not None and judg.get("creative_checks"):
            # A negative creative verdict that is the only reason an otherwise fundable pair is not funded
            # gets one re-check by the stronger model on the media; then the plan is recomputed
            force = set()
            funded_scopes = {a["scope_id"] for a in plan["allocations"]}
            for p in plan["pairs"]:
                cr = p.get("creative_requirement")
                if cr and cr.get("complies") is False and p["why_not"] and plan["unallocated_usd"] > 0 and \
                        p["scope_id"] not in funded_scopes and \
                        all(w.startswith("creative requirement") for w in p["why_not"]):
                    lid = p["limit"]["limit_id"] if p["limit"] else None
                    force |= {(c["ad_id"], c.get("limit_id")) for c in judg["creative_checks"]
                              if c["ad_id"] == p["ad_id"] and c.get("limit_id") in (lid, None) and c.get("complies") is False}
            if force:
                judg["creative_checks"] = escalate_checks(cfg.llm_escalate, ev, tools, judg, judg["creative_checks"],
                                                          played_windows(ev), tracer, force=force)
                plan = compute_plan(ev, judg, cfg.rules)
        tracer.log("plan", allocations=plan["allocations"], unallocated=plan["unallocated_usd"], test=plan["test"],
                   video=plan["video"], comparisons=plan["comparisons"], judgements=judg,
                   pairs=[{k: p.get(k) for k in ("ad_id", "scope_id", "spend_c", "outcomes", "outcome_status", "sec_num",
                                                "sec_den", "sec_rate", "sec_status", "meets_limit", "cpo", "net_value",
                                                "net_per_dollar", "outcomes_per_100usd", "value_per_outcome",
                                                "why_not", "rank", "allocated_c", "sensitivity", "projected_outcomes",
                                                "sec_settles_on", "outcome_settles_on")}
                          | {"limit_id": p["limit"]["limit_id"] if p["limit"] else None} for p in plan["pairs"]])
        media = {}
        if cfg.use_model and cfg.media is not None:
            for a in sorted({p["ad_id"] for p in plan["pairs"]} | {x for c in plan["comparisons"] for arm in c["arms"] for x in arm["ad_ids"]}):
                ins = tools.inspect_creative(a)
                if "error" not in ins:
                    media[a] = ins
        if cfg.use_model and cfg.llm is not None:
            written, wmeta = run_writer(cfg.llm, ev, plan, judg, media, tracer)
        else:
            written = {"creative_recommendations": [], "analyzed_findings": template_findings(plan, req),
                       "proposed_test": None, "rationale": template_rationale(plan, req)}
            wmeta = {"fallback": True, "reason": "model disabled"}
            tracer.log("writer", **wmeta)
        recs = [{k: c.get(k) for k in ("ad_variant_id", "element", "reference", "proposed_change", "reason", "source_id")}
                for c in written["creative_recommendations"]]
        row = {"case_id": case_id,
               "allocations_json": cj(allocations_json(plan)),
               "unallocated_budget_usd": plan["unallocated_usd"],
               "decision_metrics_json": cj(decision_metrics(plan, req)),
               "creative_recommendations_json": cj(recs),
               "comparisons_json": cj(build_comparisons(plan, written, req)),
               "evidence_refs_json": cj(cite_mentioned(build_evidence_refs(plan, written, ev),
                                                       [written["rationale"]] + [f.get("finding", "") for f in written.get("analyzed_findings") or []]
                                                       + [json.dumps(written.get("creative_recommendations") or [], ensure_ascii=False)],
                                                       ev, plan)),
               "rationale": written["rationale"]}
        tracer.log("case_end", status="ok", card_fallback=card_meta.get("fallback"), writer_fallback=wmeta.get("fallback"),
                   card_rejections=len(card_meta.get("rejected") or []), row=row)
    except Exception as e:  # a valid, empty plan is still written for this case
        tracer.log("case_end", status="error", error=f"{type(e).__name__}: {e}", tb=traceback.format_exc()[-2000:])
        row = {"case_id": case_id, "allocations_json": "[]", "unallocated_budget_usd": float(req.get("budget_usd") or 0),
               "decision_metrics_json": "[]", "creative_recommendations_json": "[]", "comparisons_json": "[]",
               "evidence_refs_json": cj([{"source_id": case_id, "detail": "Agent error; budget held."}]),
               "rationale": "The agent could not complete this case, so the budget is held."}
    tracer.write()
    return row
