"""Campaign budget agent — generate output.csv from marketing requests.

Usage (from the repository root):
    python3 code/main.py                         # 500 scored requests -> ./output.csv
    python3 code/main.py --samples               # 37 samples -> code/runs/samples/output.csv
    python3 code/main.py --cases case_36,case_37 --run-name dev
    python3 code/main.py --no-model              # deterministic core + templates only
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from agent.data import CODE_DIR, REPO_ROOT, Dataset  # noqa: E402
from agent.llm import LLM  # noqa: E402
from agent.media import MediaInspector  # noqa: E402
from agent.pipeline import OUTPUT_COLUMNS, Config, run_case  # noqa: E402


def write_csv(rows: list[dict], path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=OUTPUT_COLUMNS, lineterminator="\n", quoting=csv.QUOTE_MINIMAL)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", help="folder with the challenge dataset (default: $CAMPAIGN_DATASET_DIR, else dataset/ beside the folder that holds main.py)")
    ap.add_argument("--requests", help="requests CSV (default: dataset/marketing_requests.csv)")
    ap.add_argument("--samples", action="store_true", help="run the 37 sample requests")
    ap.add_argument("--output", help="output CSV path")
    ap.add_argument("--cases", help="comma-separated case ids to run")
    ap.add_argument("--limit", type=int, help="run only the first N requests")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--model", default="sonnet")
    ap.add_argument("--escalation-model", default="opus",
                    help="model for one re-check of undecided creative checks on the played frames ('none' to disable)")
    ap.add_argument("--no-model", action="store_true", help="skip model calls (deterministic fallback)")
    ap.add_argument("--offline", action="store_true", help="use cached model responses only")
    ap.add_argument("--run-name", help="name for traces/usage (default: scored or samples)")
    a = ap.parse_args(argv)

    ds = Dataset(a.data) if a.data else Dataset()
    req_path = Path(a.requests) if a.requests else ds.root / ("sample_marketing_requests.csv" if a.samples else "marketing_requests.csv")
    run_name = a.run_name or ("samples" if a.samples else "scored")
    out_path = Path(a.output) if a.output else (CODE_DIR / "runs" / run_name / "output.csv" if (a.samples or a.cases or a.limit)
                                                else REPO_ROOT / "output.csv")
    run_dir = CODE_DIR / "runs" / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    usage_log = run_dir / "usage.jsonl"
    if usage_log.exists():
        usage_log.unlink()

    reqs = ds.load_requests(req_path)
    if a.cases:
        want = set(a.cases.split(","))
        reqs = [r for r in reqs if r["case_id"] in want]
    if a.limit:
        reqs = reqs[: a.limit]

    llm = None if a.no_model else LLM(model=a.model, cache_dir=CODE_DIR / "cache", usage_log=usage_log,
                                      offline_cache_only=a.offline)
    media = MediaInspector(ds, llm, CODE_DIR / "cache") if llm else None
    escalate = None if (a.no_model or a.escalation_model == "none") else LLM(
        model=a.escalation_model, cache_dir=CODE_DIR / "cache", usage_log=usage_log, offline_cache_only=a.offline)
    cfg = Config(ds=ds, llm=llm, media=media, trace_dir=CODE_DIR / "traces" / run_name, use_model=not a.no_model,
                 llm_escalate=escalate)

    t0 = time.time()
    rows: dict[str, dict] = {}
    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        futs = {ex.submit(run_case, r["case_id"], cfg): r["case_id"] for r in reqs}
        for i, f in enumerate(as_completed(futs), 1):
            cid = futs[f]
            rows[cid] = f.result()
            if i % 10 == 0 or i == len(futs):
                print(f"[{time.time() - t0:7.1f}s] {i}/{len(futs)} done (last {cid})", flush=True)
    ordered = [rows[r["case_id"]] for r in reqs]
    write_csv(ordered, out_path)
    print(f"wrote {len(ordered)} rows to {out_path} in {time.time() - t0:.1f}s; usage log {usage_log}")


if __name__ == "__main__":
    main()
