"""Read-only access to the challenge dataset (SQLite files, CSVs, briefs, media)."""
from __future__ import annotations

import csv
import os
import sqlite3
import threading
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = CODE_DIR.parent
DEFAULT_DATASET = Path(os.environ.get("CAMPAIGN_DATASET_DIR", REPO_ROOT / "dataset"))

DATABASES = {
    "case_scopes": "case_scopes.sqlite",
    "ads": "ads.sqlite",
    "ad_limits": "ad_limits.sqlite",
    "delivery_report": "delivery_report.sqlite",
    "outcome_reports": "outcome_reports.sqlite",
    "secondary_reports": "secondary_reports.sqlite",
    "ab_tests": "ab_tests.sqlite",
    "video_segment_metrics": "video_segment_metrics.sqlite",
}


class Dataset:
    """Opens every SQLite file read-only. One connection per thread."""

    def __init__(self, root: Path | str = DEFAULT_DATASET):
        self.root = Path(root)
        missing = [f for f in DATABASES.values() if not (self.root / f).exists()]
        if missing:
            raise FileNotFoundError(f"dataset files missing under {self.root}: {missing}")
        self._local = threading.local()
        self._requests: dict[str, dict] | None = None

    # -- connections -------------------------------------------------
    def _conn(self) -> sqlite3.Connection:
        conn = getattr(self._local, "conn", None)
        if conn is None:
            conn = sqlite3.connect("file::memory:", uri=True, check_same_thread=False)
            conn.row_factory = sqlite3.Row
            for alias, fname in DATABASES.items():
                uri = (self.root / fname).resolve().as_uri() + "?mode=ro"
                conn.execute(f"ATTACH DATABASE ? AS {alias}_db", (uri,))
            self._local.conn = conn
        return conn

    def query(self, sql: str, params: tuple = ()) -> list[dict]:
        return [dict(r) for r in self._conn().execute(sql, params)]

    # -- CSV inputs --------------------------------------------------
    def load_requests(self, path: Path | str) -> list[dict]:
        with open(path, newline="", encoding="utf-8") as fh:
            return list(csv.DictReader(fh))

    def all_requests(self) -> dict[str, dict]:
        """Scored and sample requests keyed by case_id (used by get_case)."""
        if self._requests is None:
            out: dict[str, dict] = {}
            for name in ("sample_marketing_requests.csv", "marketing_requests.csv"):
                p = self.root / name
                if p.exists():
                    for row in self.load_requests(p):
                        out[row["case_id"]] = row
            self._requests = out
        return self._requests

    def brief_path(self, campaign_id: str) -> Path | None:
        for p in sorted((self.root / "campaign_briefs").glob("*.md")):
            if f"`{campaign_id}`" in p.read_text(encoding="utf-8"):
                return p
        return None

    def media_path(self, rel: str) -> Path:
        return self.root / rel
