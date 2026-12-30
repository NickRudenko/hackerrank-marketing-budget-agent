"""The deterministic core must reproduce every sample allocation and metric (no model input)."""
import csv
import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent.core import compute_plan, gather_evidence, decision_metrics, allocations_json  # noqa: E402
from agent.data import Dataset  # noqa: E402
from agent.tools import Tools  # noqa: E402
from agent.trace import Tracer  # noqa: E402

DS = Dataset()
SAMPLES = {r["case_id"]: r for r in DS.load_requests(DS.root / "sample_marketing_requests.csv")}
with open(DS.root / "sample_output.csv", newline="", encoding="utf-8") as fh:
    EXPECTED = {r["case_id"]: r for r in csv.DictReader(fh)}


def run_core(case_id):
    req = SAMPLES[case_id]
    tools = Tools(DS, Tracer(case_id), as_of=req["as_of"])
    ev = gather_evidence(tools, case_id)
    plan = compute_plan(ev, None)
    return req, plan


def norm_alloc(rows):
    return sorted((a["ad_variant_id"], a["scope"]["scope_id"], round(float(a["allocation_usd"]), 2)) for a in rows)


class TestSampleAllocations(unittest.TestCase):
    def test_all_samples(self):
        failures = []
        for cid in SAMPLES:
            req, plan = run_core(cid)
            exp = EXPECTED[cid]
            got = norm_alloc(allocations_json(plan))
            want = norm_alloc(json.loads(exp["allocations_json"]))
            if got != want:
                failures.append(f"{cid} allocations: got {got} want {want}")
            if round(float(plan["unallocated_usd"]), 2) != round(float(exp["unallocated_budget_usd"]), 2):
                failures.append(f"{cid} unallocated: got {plan['unallocated_usd']} want {exp['unallocated_budget_usd']}")
            got_m = {(m["ad_variant_id"], m["scope"]["scope_id"]): m for m in decision_metrics(plan, req)}
            for m in json.loads(exp["decision_metrics_json"]):
                key = (m["ad_variant_id"], m["scope"]["scope_id"])
                g = got_m.get(key)
                if g is None:
                    failures.append(f"{cid} metric row missing {key}")
                    continue
                for part in ("primary", "secondary"):
                    for f in ("value", "status", "meets_limit"):
                        if f not in m[part]:
                            continue
                        a, b = g[part].get(f), m[part][f]
                        if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
                            same = abs(a - b) < 0.006
                        else:
                            same = a == b
                        if not same:
                            failures.append(f"{cid} {key} {part}.{f}: got {a} want {b}")
            extra = set(got_m) - {(m["ad_variant_id"], m["scope"]["scope_id"]) for m in json.loads(exp["decision_metrics_json"])}
            if extra:
                failures.append(f"{cid} extra metric rows {sorted(extra)}")
        self.assertEqual(failures, [], "\n" + "\n".join(failures))


if __name__ == "__main__":
    unittest.main()
