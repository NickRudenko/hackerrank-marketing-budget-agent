"""Analyse every creative once (cached by file hash). Usage: python3 code/prepare_media.py [--workers 3]"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from agent.data import CODE_DIR, Dataset  # noqa: E402
from agent.llm import LLM  # noqa: E402
from agent.media import MediaInspector, analyse_all  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--data", help="folder with the challenge dataset (default: $CAMPAIGN_DATASET_DIR, else dataset/ beside the folder that holds main.py)")
ap.add_argument("--workers", type=int, default=3)
ap.add_argument("--model", default="sonnet")
a = ap.parse_args()
ds = Dataset(a.data) if a.data else Dataset()
llm = LLM(model=a.model, cache_dir=CODE_DIR / "cache", usage_log=CODE_DIR / "cache" / "usage_media.jsonl")
print(json.dumps(analyse_all(ds, MediaInspector(ds, llm, CODE_DIR / "cache"), a.workers), indent=1))
