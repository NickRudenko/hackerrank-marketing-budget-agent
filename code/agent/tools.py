"""Typed retrieval tools. Every call is recorded in the case trace.

Cutoff: tools that read dated reports return only rows with reported_on <= as_of
when enforce_cutoff is True (the default). The number of hidden rows is logged so
the evaluator can confirm the cutoff was applied.
"""
from __future__ import annotations

from typing import Callable

from .data import Dataset
from .trace import Tracer


def _ph(items) -> str:
    return ",".join("?" * len(items))


class Tools:
    def __init__(self, ds: Dataset, tracer: Tracer, as_of: str | None = None,
                 enforce_cutoff: bool = True, media_inspector: Callable | None = None):
        self.ds = ds
        self.tracer = tracer
        self.as_of = as_of
        self.enforce_cutoff = enforce_cutoff
        self.media_inspector = media_inspector

    # -- helpers -----------------------------------------------------
    def _cut(self, rows: list[dict], date_field: str = "reported_on") -> tuple[list[dict], int]:
        if not self.enforce_cutoff or not self.as_of:
            return rows, 0
        keep = [r for r in rows if r[date_field] <= self.as_of]
        return keep, len(rows) - len(keep)

    def _record(self, name: str, args: dict, result, **extra):
        self.tracer.tool(name, args, result)
        if extra:
            self.tracer.events[-1].update(extra)
        return result

    # -- tools -------------------------------------------------------
    def get_case(self, case_id: str) -> dict:
        req = dict(self.ds.all_requests()[case_id])
        return self._record("get_case", {"case_id": case_id}, req)

    def get_brief(self, campaign_id: str) -> dict:
        p = self.ds.brief_path(campaign_id)
        res = {"campaign_id": campaign_id, "file": p.name if p else None,
               "text": p.read_text(encoding="utf-8") if p else None}
        return self._record("get_brief", {"campaign_id": campaign_id}, res)

    def get_scopes(self, case_id: str) -> list[dict]:
        rows = self.ds.query("SELECT * FROM case_scopes_db.case_scopes WHERE case_id = ? ORDER BY scope_id", (case_id,))
        return self._record("get_scopes", {"case_id": case_id}, rows)

    def get_deliveries(self, scope_ids: list[str]) -> list[dict]:
        if not scope_ids:
            return self._record("get_deliveries", {"scope_ids": []}, [])
        rows = self.ds.query(
            f"""SELECT d.*, a.campaign_id, a.ad_copy, a.cta, a.media_path, a.ad_source, a.brand
                FROM delivery_report_db.delivery_report d JOIN ads_db.ads a USING (ad_id)
                WHERE d.scope_id IN ({_ph(scope_ids)}) ORDER BY d.scope_id, d.ad_id, d.delivery_id""",
            tuple(scope_ids))
        rows, hidden = self._cut(rows, "delivery_date")
        return self._record("get_deliveries", {"scope_ids": scope_ids}, rows, hidden_after_cutoff=hidden)

    def get_outcomes(self, delivery_ids: list[str]) -> list[dict]:
        if not delivery_ids:
            return self._record("get_outcomes", {"delivery_ids": []}, [])
        rows = self.ds.query(
            f"SELECT * FROM outcome_reports_db.outcome_reports WHERE delivery_id IN ({_ph(delivery_ids)}) "
            "ORDER BY delivery_id, event, reported_on", tuple(delivery_ids))
        rows, hidden = self._cut(rows)
        return self._record("get_outcomes", {"delivery_ids": delivery_ids}, rows, hidden_after_cutoff=hidden)

    def get_secondary(self, delivery_ids: list[str]) -> list[dict]:
        if not delivery_ids:
            return self._record("get_secondary", {"delivery_ids": []}, [])
        rows = self.ds.query(
            f"SELECT * FROM secondary_reports_db.secondary_reports WHERE delivery_id IN ({_ph(delivery_ids)}) "
            "ORDER BY delivery_id, metric, reported_on", tuple(delivery_ids))
        rows, hidden = self._cut(rows)
        return self._record("get_secondary", {"delivery_ids": delivery_ids}, rows, hidden_after_cutoff=hidden)

    def get_ad_limits(self, scope_ids: list[str]) -> list[dict]:
        """Limits reported by the cutoff. Which one governs is decided in the core (R9)."""
        if not scope_ids:
            return self._record("get_ad_limits", {"scope_ids": []}, [])
        rows = self.ds.query(
            f"SELECT * FROM ad_limits_db.ad_limits WHERE scope_id IN ({_ph(scope_ids)}) "
            "ORDER BY scope_id, ad_id, effective_on, limit_id", tuple(scope_ids))
        rows, hidden = self._cut(rows)
        return self._record("get_ad_limits", {"scope_ids": scope_ids}, rows, hidden_after_cutoff=hidden)

    def get_ab_tests(self, delivery_ids: list[str]) -> list[dict]:
        """All arm rows of every comparison that touches the given deliveries."""
        if not delivery_ids:
            return self._record("get_ab_tests", {"delivery_ids": []}, [])
        rows = self.ds.query(
            f"""SELECT * FROM ab_tests_db.ab_tests WHERE comparison_id IN (
                    SELECT comparison_id FROM ab_tests_db.ab_tests WHERE delivery_id IN ({_ph(delivery_ids)}))
                ORDER BY comparison_id, arm_id, delivery_id""", tuple(delivery_ids))
        rows, hidden = self._cut(rows)
        return self._record("get_ab_tests", {"delivery_ids": delivery_ids}, rows, hidden_after_cutoff=hidden)

    def get_video_segments(self, delivery_ids: list[str]) -> list[dict]:
        if not delivery_ids:
            return self._record("get_video_segments", {"delivery_ids": []}, [])
        rows = self.ds.query(
            f"SELECT * FROM video_segment_metrics_db.video_segment_metrics WHERE delivery_id IN ({_ph(delivery_ids)}) "
            "ORDER BY delivery_id, segment_start_ms", tuple(delivery_ids))
        rows, hidden = self._cut(rows)
        return self._record("get_video_segments", {"delivery_ids": delivery_ids}, rows, hidden_after_cutoff=hidden)

    def get_peer_benchmarks(self, campaign_id: str) -> list[dict]:
        """Peer (competitor) ads filed under this campaign, with their scopes and visible reports."""
        ads = self.ds.query("SELECT * FROM ads_db.ads WHERE campaign_id = ? AND ad_source = 'peer' ORDER BY ad_id",
                            (campaign_id,))
        out = []
        for ad in ads:
            dels = self.ds.query(
                """SELECT d.*, s.country, s.region, s.audience, s.platform, s.channel, s.language
                   FROM delivery_report_db.delivery_report d JOIN case_scopes_db.case_scopes s USING (scope_id)
                   WHERE d.ad_id = ? AND s.case_id IS NULL ORDER BY d.delivery_id""", (ad["ad_id"],))
            dels, _ = self._cut(dels, "delivery_date")
            for d in dels:
                outs = self.ds.query("SELECT * FROM outcome_reports_db.outcome_reports WHERE delivery_id = ?",
                                     (d["delivery_id"],))
                d["outcomes"], _ = self._cut(outs)
            out.append({**ad, "deliveries": dels})
        return self._record("get_peer_benchmarks", {"campaign_id": campaign_id}, out)

    def get_ads(self, ad_ids: list[str]) -> list[dict]:
        if not ad_ids:
            return self._record("get_ads", {"ad_ids": []}, [])
        rows = self.ds.query(f"SELECT * FROM ads_db.ads WHERE ad_id IN ({_ph(ad_ids)}) ORDER BY ad_id", tuple(ad_ids))
        return self._record("get_ads", {"ad_ids": ad_ids}, rows)

    def inspect_creative(self, ad_id: str) -> dict:
        """Cached multimodal description of the ad's served media (see media.py)."""
        ad = self.ds.query("SELECT * FROM ads_db.ads WHERE ad_id = ?", (ad_id,))
        if not ad:
            res = {"ad_id": ad_id, "error": "unknown ad"}
        elif not ad[0]["media_path"]:
            res = {"ad_id": ad_id, "media_path": "", "kind": "text_only", "ad_copy": ad[0]["ad_copy"], "cta": ad[0]["cta"]}
        elif self.media_inspector is None:
            res = {"ad_id": ad_id, "media_path": ad[0]["media_path"], "error": "media inspection unavailable"}
        else:
            res = {"ad_id": ad_id, **self.media_inspector(ad[0]["media_path"])}
        return self._record("inspect_creative", {"ad_id": ad_id}, res, cache_hit=res.get("cache_hit"))
