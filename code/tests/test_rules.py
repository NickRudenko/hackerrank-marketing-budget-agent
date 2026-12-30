"""Unit tests for the rules in docs/DESIGN.md, each built from a real scored case.

Judgements are hand-written in the validated decision-card format, quoting the real
source text, so these tests pin the core's behaviour independent of the model.
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent.core import compute_plan, gather_evidence, Rules  # noqa: E402
from agent.data import Dataset  # noqa: E402
from agent.tools import Tools  # noqa: E402
from agent.trace import Tracer  # noqa: E402

DS = Dataset()


def evidence(case_id, enforce_cutoff=True):
    req = DS.all_requests()[case_id]
    return gather_evidence(Tools(DS, Tracer(case_id), as_of=req["as_of"], enforce_cutoff=enforce_cutoff), case_id)


def pair(plan, ad, scope):
    return next(p for p in plan["pairs"] if p["ad_id"] == ad and p["scope_id"] == scope)


def allocs(plan):
    return sorted((a["ad_id"], a["scope_id"], a["amount_usd"]) for a in plan["allocations"])


class TestScoredRules(unittest.TestCase):
    def test_r1_cutoff_hides_later_rows(self):
        # case_164: the signed review reported 2026-01-30 is after as_of 2026-01-29.
        ev = evidence("case_164")
        self.assertNotIn("outcome-report_1882", {o["report_id"] for o in ev["outcomes"]})

    def test_r8_final_reconciliation_replaces_open_review(self):
        # case_43: open "Qualification review" row (count NULL) then the final row (20) on as_of.
        plan = compute_plan(evidence("case_43"))
        p = pair(plan, "ad_41", "scope_333")
        self.assertEqual((p["outcome_status"], p["outcomes"]), ("confirmed", 20))
        self.assertEqual(p["outcome_report_ids"], ["outcome-report_1643"])

    def test_r9_latest_limit_in_effect(self):
        # case_50: limits $91 (provisional, Jan 22), $47 (signed, Jan 26), $42 (Jan 28 > as_of Jan 27).
        ev = evidence("case_50")
        plan = compute_plan(ev)
        p = pair(plan, "ad_01", "scope_287")
        self.assertEqual(p["limit"]["limit_id"], "ad-limit_10")
        self.assertIn(("ad_01", "scope_287", 47), allocs(plan))
        broken = compute_plan(ev, rules=Rules(limit_pick="earliest"))
        self.assertEqual(pair(broken, "ad_01", "scope_287")["limit"]["limit_id"], "ad-limit_09")

    def test_r10_indivisible_block_and_selection(self):
        # case_440: two signed indivisible blocks ($65 ad_28, $138 ad_29); request: one block, higher projected count.
        ev = evidence("case_440")
        judg = {
            "limit_conditions": [
                {"limit_id": "ad-limit_710", "kind": "indivisible", "block_usd": 65, "quote": "No partial placement."},
                {"limit_id": "ad-limit_712", "kind": "indivisible", "block_usd": 138, "quote": "No partial placement."}],
            "selection": {"max_placements": 1, "rank_by": "projected_outcomes",
                          "quote": "Book at most one complete block at its signed amount."},
        }
        plan = compute_plan(ev, judg)
        self.assertEqual(allocs(plan), [("ad_29", "scope_556", 138)])
        self.assertEqual(pair(plan, "ad_29", "scope_556")["projected_outcomes"], 19)  # floor(138/447.08*64)
        self.assertEqual(pair(plan, "ad_28", "scope_556")["projected_outcomes"], 12)  # floor(65/447.08*88)
        # Without the selection directive, the cheaper block is booked whole and the other does not fit.
        plain = compute_plan(ev, {"limit_conditions": judg["limit_conditions"]})
        self.assertEqual(allocs(plain), [("ad_28", "scope_556", 65)])

    def test_r11_creative_requirement(self):
        # case_241: signed handoff requires the general-edition cover; ad_210 serves the finserv cover.
        ev = evidence("case_241")
        cond = [{"limit_id": lid, "kind": "creative_requirement",
                 "requirement": "The visible cover must be the general edition, with no “for Financial Services” label.",
                 "quote": "The visible cover must be the general edition"} for lid in ("ad-limit_879", "ad-limit_880")]
        unverified = compute_plan(ev, {"limit_conditions": cond})
        self.assertEqual(allocs(unverified), [])
        checks = [{"ad_id": "ad_211", "limit_id": "ad-limit_879", "complies": True, "evidence": "general edition cover"},
                  {"ad_id": "ad_210", "limit_id": "ad-limit_880", "complies": False, "evidence": "for Financial Services label"}]
        plan = compute_plan(ev, {"limit_conditions": cond, "creative_checks": checks})
        self.assertEqual([a[0] for a in allocs(plan)], ["ad_211"])
        self.assertIn("creative requirement not met", pair(plan, "ad_210", "scope_1186")["why_not"])

    def test_r12_untrusted_row_excluded(self):
        # case_164: the latest visible row is an operational dashboard export (27); signed reconciliation is 23.
        ev = evidence("case_164")
        naive = compute_plan(ev)
        self.assertEqual(pair(naive, "ad_01", "scope_400")["outcomes"], 27)
        judg = {"untrusted_rows": [{"source_id": "outcome-report_5212", "reason": "operational dashboard export",
                                    "quote": "Operational dashboard export."}]}
        plan = compute_plan(ev, judg)
        self.assertEqual(pair(plan, "ad_01", "scope_400")["outcomes"], 23)

    def test_r13_question_terms_contribution_and_shared_cap(self):
        # case_36: contribution $22 (ad_09) and $25 (ad_11), effective 2026-12-15, as_of 2026-12-16.
        ev = evidence("case_36")
        judg = {"outcome_values": [
            {"ad_id": "ad_09", "value_usd": 22, "effective_on": "2026-12-15", "quote": "$22 per qualifying unit for ad_09"},
            {"ad_id": "ad_11", "value_usd": 25, "effective_on": "2026-12-15", "quote": "$25 for ad_11"}]}
        plan = compute_plan(ev, judg)
        for p in plan["pairs"]:
            if p["ad_id"] in ("ad_09", "ad_11") and p["outcomes"] is not None:
                unit = 22 if p["ad_id"] == "ad_09" else 25
                self.assertAlmostEqual(p["net_value"], round(p["outcomes"] * unit - p["spend_c"] / 100, 2))
        # case_82: shared cap $133 (effective 2026-09-29) replaced by $110 (2026-10-05); as_of 2026-10-06.
        ev82 = evidence("case_82")
        caps = {"caps": [
            {"scope_id": None, "ad_id": None, "amount_usd": 133, "effective_on": "2026-09-29", "quote": "was $133"},
            {"scope_id": None, "ad_id": None, "amount_usd": 110, "effective_on": "2026-10-05", "quote": "is $110"}]}
        plan82 = compute_plan(ev82, caps)
        self.assertLessEqual(plan82["allocated_usd"], 110)

    def test_r14_zero_capacity_closes_pair(self):
        # case_62: limit with remaining_capacity 0 and $0 spend.
        plan = compute_plan(evidence("case_62"))
        closed = [p for p in plan["pairs"] if p["limit"] and p["limit"]["limit_id"] == "ad-limit_138"]
        self.assertTrue(closed and "ad limit is $0" in closed[0]["why_not"])

    def test_r7_test_slot_feasibility(self):
        # case_433: standard slot (24/arm at 12/day, +2 review days from Feb 22) vs accelerated (16/arm at 16/day).
        ev = evidence("case_433")
        q = "Compute the result date by adding full delivery days and then full review days to the start date."
        judg = {"test": {"needed_by": "2026-02-25", "arms": 2, "quote": "with a settled result by February 25",
                         "options": [
                             {"name": "standard", "cost_total_usd": 28, "min_units_per_arm": 24, "available_units_per_arm": 30,
                              "units_per_arm_per_day": 12, "start_date": "2026-02-22", "review_days": 2,
                              "source_id": "ad-limit_698", "quote": q},
                             {"name": "accelerated", "cost_total_usd": 22, "min_units_per_arm": 16, "available_units_per_arm": 17,
                              "units_per_arm_per_day": 16, "start_date": "2026-02-22", "review_days": 2,
                              "source_id": "ad-limit_698", "quote": q}]}}
        plan = compute_plan(ev, judg)
        t = plan["test"]
        opts = {o["name"]: o for o in t["options"]}
        self.assertEqual(opts["standard"]["result_date"], "2026-02-26")
        self.assertFalse(opts["standard"]["fits_deadline"])
        self.assertEqual(opts["accelerated"]["result_date"], "2026-02-25")
        self.assertTrue(opts["accelerated"]["fits_deadline"])
        self.assertEqual(t["chosen"], "accelerated")
        self.assertEqual(t["available_for_test_usd"], 140 - plan["allocated_usd"])

    def test_r7_test_budget_from_question_prices(self):
        # case_637 (sample): $25 per arm, two arms, $30 left after the $120 rollout -> does not fit, $20 short.
        ev = evidence("case_637")
        judg = {"test": {"arms": 2, "quote": "$25-per-arm minimum",
                         "options": [{"name": "verification message", "cost_per_arm_usd": 25, "source_id": "question",
                                      "quote": "$25-per-arm minimum"}]}}
        t = compute_plan(ev, judg)["test"]
        self.assertEqual((t["estimated_cost_usd"], t["available_for_test_usd"], t["fits_budget"], t["shortfall_usd"]),
                         (50, 30, False, 20))


    def test_pending_row_stays_pending_when_flagged(self):
        # case_118: outcome-report_1793 has a null count ("Qualification review still open"), settles 2026-11-09.
        ev = evidence("case_118")
        plan = compute_plan(ev, {"untrusted_rows": [{"source_id": "outcome-report_1793", "quote": "test", "reason": "test"}]})
        self.assertEqual(pair(plan, "ad_37", "scope_376")["outcome_status"], "pending")

    def test_r15_worst_case_bound_on_pending_audit(self):
        # case_642: 98 of 100 adjudicated with 0 misroutes, two unresolved, each can add at most one; worst case 2% <= 2%.
        from agent.decision_card import question_secondary_bound
        ev = evidence("case_642")
        b = question_secondary_bound(ev["request"]["question"])
        self.assertEqual((b["known"], b["max_additional"], b["denominator"]), (0, 2, 100))
        self.assertEqual(allocs(compute_plan(ev, {"secondary_bound": b})), [("ad_191", "scope_1462", 140)])
        # case_643: one recorded misroute, worst case 3% fails, so the English arm keeps the budget.
        ev = evidence("case_643")
        b = question_secondary_bound(ev["request"]["question"])
        self.assertEqual(allocs(compute_plan(ev, {"secondary_bound": b})), [("ad_107", "scope_1464", 140)])

    def test_per_arm_price_from_request(self):
        # case_91: "A useful comparison requires at least $24 of media per arm." -> two arms cost $48.
        from agent.decision_card import question_test_price
        ev = evidence("case_91")
        t = question_test_price(ev["request"]["question"], {"arms": 2, "needed_by": None, "options": []})
        self.assertEqual(t["options"][0]["cost_per_arm_usd"], 24)
        plan = compute_plan(ev, {"test": t})
        self.assertEqual(plan["test"]["estimated_cost_usd"], 48)
        self.assertEqual(plan["test"]["fits_budget"], 48 <= plan["test"]["available_for_test_usd"])
        # a card option that already carries a price is kept as it is
        priced = {"arms": 2, "options": [{"cost_per_arm_usd": 30}]}
        self.assertIs(question_test_price(ev["request"]["question"], priced), priced)

    def test_projected_net_for_reservations(self):
        # case_145: project whole outcomes for the $125 reservation, then (contribution - $2 incentive) x outcomes - price.
        from agent.core import decision_metrics
        from agent.decision_card import question_projection
        ev = evidence("case_145")
        q = '"Contribution is ${v}.00 per qualifying order, after merchandise and fulfillment costs and before the per-order incentive."'
        judg = {"outcome_values": [
            {"ad_id": "ad_92", "value_usd": 28, "quote": q.format(v=28), "effective_on": "2026-09-24", "source_id": "ad-limit_749"},
            {"ad_id": "ad_93", "value_usd": 18, "quote": q.format(v=18), "effective_on": "2026-09-24", "source_id": "ad-limit_751"}],
            "selection": question_projection(ev["request"], {"max_placements": 1, "rank_by": "objective", "quote": "x"})}
        self.assertEqual(judg["selection"]["rank_by"], "total_net_value")
        plan = compute_plan(ev, judg)
        prim = {m["ad_variant_id"]: m["primary"] for m in decision_metrics(plan, ev["request"])}
        self.assertEqual((prim["ad_92"]["value"], prim["ad_92"]["status"]), (343.0, "projected"))
        self.assertEqual(prim["ad_93"]["value"], 259.0)
        self.assertEqual([a[0] for a in allocs(plan)], ["ad_92"])

    def test_r16_fixed_booking_options(self):
        # case_442: Seattle standalone projects 3/20 = 15% uninstalls, over the 12% per-market cap, so the bundle wins.
        from agent.decision_card import question_booking_options
        ev = evidence("case_442")
        plan = compute_plan(ev, {"booking_options": question_booking_options(ev["request"]["question"])})
        self.assertEqual(allocs(plan), [("ad_12", "scope_294", 58), ("ad_13", "scope_293", 42)])
        self.assertEqual(plan["unallocated_usd"], 20)
        # case_293: no market cap, both standalone buys at 4/40 = 10% meet the 10% limit and give 20 orders
        ev = evidence("case_293")
        plan = compute_plan(ev, {"booking_options": question_booking_options(ev["request"]["question"])})
        self.assertEqual(allocs(plan), [("ad_12", "scope_292", 60), ("ad_13", "scope_291", 60)])

    def test_superseded_null_row_is_excluded_not_pending(self):
        # case_74: outcome-report_1707 (null, 05-02) was replaced by outcome-report_1708 (22, 05-05)
        ev = evidence("case_74")
        judg = {"untrusted_rows": [{"source_id": "outcome-report_1707", "reason": "review still open; superseded"}]}
        refs = {r["source_id"]: r["detail"] for r in compute_plan(ev, judg)["evidence_refs"]}
        self.assertTrue(refs["outcome-report_1707"].startswith("Excluded: "))


class TestFundedTotals(unittest.TestCase):
    def test_pooled_counts_across_booked_ads(self):
        # case_07 asks for the combined household count and the pooled transfer failure rate.
        t = compute_plan(evidence("case_07"))["funded_totals"]
        self.assertEqual(t["qualifying_outcomes"], 26)
        self.assertEqual((t["secondary_numerator"], t["secondary_denominator"]), (2, 28))
        self.assertEqual(t["secondary_rate_pct"], 7.14)

    def test_room_to_expand_respects_scope_cap(self):
        # case_31: Northeast booking is at its $79 cap; West Coast has $7 left under its cap.
        t = compute_plan(evidence("case_31"))["funded_totals"]
        self.assertEqual(t["room_to_expand_usd"], {"ad_139@scope_82": 0, "ad_139@scope_61": 7})


class TestCardValidation(unittest.TestCase):
    def test_contribution_dated_by_its_limit_row(self):
        # case_291: per-ad contribution is quoted from a signed limit row; its effective date is the row's date.
        from agent.decision_card import validate
        ev = evidence("case_291")
        raw = {"outcome_values": [{"ad_id": "ad_128", "value_usd": 7.55, "effective_on": "2026-05-06",
                                   "quote": "Contribution is $7.55 per qualifying order, after merchandise and fulfillment costs and before the per-order incentive."}],
               "incentives": [], "min_outcomes": None, "caps": [], "selection": None, "test": None, "untrusted_rows": [],
               "limit_conditions": [], "governing_limits": [], "inspect_creative": []}
        judg, rejected = validate(raw, ev)
        self.assertEqual(len(judg["outcome_values"]), 1, rejected)
        plan = compute_plan(ev, judg)
        self.assertIsNotNone(pair(plan, "ad_128", "scope_475")["net_value"])
        bad = dict(raw, outcome_values=[dict(raw["outcome_values"][0], effective_on="2026-04-01")])
        self.assertEqual(validate(bad, ev)[0]["outcome_values"], [])


class TestQuestionCreativeRequirement(unittest.TestCase):
    def test_request_level_creative_requirement_gates_funding(self):
        # case_171: "Placement approval requires the shipped creative to use weekend retailer availability multipack video."
        from agent.decision_card import question_creative_requirement
        ev = evidence("case_171")
        qr = question_creative_requirement(ev["request"]["question"])
        self.assertIn("weekend retailer availability multipack video", qr["requirement"])
        unverified = compute_plan(ev, {"question_creative_requirement": qr})
        self.assertEqual(unverified["allocations"], [])
        checked = compute_plan(ev, {"question_creative_requirement": qr, "creative_checks": [
            {"ad_id": "ad_68", "limit_id": None, "complies": True, "evidence": "test"},
            {"ad_id": "ad_67", "limit_id": None, "complies": False, "evidence": "test"}]})
        self.assertEqual({a["ad_id"] for a in checked["allocations"]}, {"ad_68"})

    def test_any_request_level_creative_check_gates_funding(self):
        # case_639: "A rollout ad can use confirmed Panchvati copy with a creative that shows the correct location or
        # displays no other store address." Both arms use the same storefront image with another store's address.
        ev = evidence("case_639")
        failed = compute_plan(ev, {"creative_checks": [
            {"ad_id": "ad_188", "limit_id": None, "complies": False, "evidence": "test"},
            {"ad_id": "ad_71", "limit_id": None, "complies": False, "evidence": "test"}]})
        self.assertEqual(failed["allocations"], [])
        passed = compute_plan(ev, {"creative_checks": [
            {"ad_id": "ad_188", "limit_id": None, "complies": True, "evidence": "test"},
            {"ad_id": "ad_71", "limit_id": None, "complies": False, "evidence": "test"}]})
        self.assertEqual({a["ad_id"] for a in passed["allocations"]}, {"ad_188"})


if __name__ == "__main__":
    unittest.main()
