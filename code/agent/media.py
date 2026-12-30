"""Creative inspection: analyse each image/video once and cache it by file hash.

Images are read directly by the model (Read tool only). Videos are sampled at 1 fps with
ffmpeg (no audio), packed into 3x3 contact sheets (9 seconds per sheet), and the model
reads the sheets with an explicit second-to-cell mapping. Results are cached as JSON under
cache/media/<sha256>.json and reused across cases.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import threading
from pathlib import Path

from .data import CODE_DIR, Dataset
from .llm import LLM

PROMPT_PATH = CODE_DIR / "prompts" / "media.md"

IMAGE_SCHEMA = {
    "type": "object",
    "properties": {
        "summary": {"type": "string"},
        "visible_text": {"type": "array", "items": {"type": "string"}},
        "elements": {"type": "array", "items": {"type": "string"}},
        "product_details": {"type": "array", "items": {"type": "string"}},
        "people": {"type": "string"},
        "setting": {"type": "string"},
        "cta_visible": {"type": ["string", "null"]},
    },
    "required": ["summary", "visible_text", "elements", "product_details"],
}

VIDEO_SCHEMA = {
    "type": "object",
    "properties": {
        "summary": {"type": "string"},
        "duration_s": {"type": "number"},
        "opening": {"type": "string", "description": "What the first 3 seconds show"},
        "timeline": {"type": "array", "minItems": 2, "items": {"type": "object", "properties": {
            "start": {"type": "string", "description": "mm:ss"}, "end": {"type": "string", "description": "mm:ss"},
            "description": {"type": "string"}, "on_screen_text": {"type": "array", "items": {"type": "string"}}},
            "required": ["start", "end", "description", "on_screen_text"]}},
        "first_appearance": {"type": "object", "properties": {
            "product": {"type": ["string", "null"]}, "brand": {"type": ["string", "null"]},
            "offer": {"type": ["string", "null"]}, "call_to_action": {"type": ["string", "null"]}}},
        "product_details": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["summary", "opening", "timeline", "first_appearance", "product_details"],
}


def file_sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class MediaInspector:
    def __init__(self, ds: Dataset, llm: LLM, cache_dir: Path):
        self.ds = ds
        self.llm = llm
        self.cache_dir = Path(cache_dir).resolve()
        self._locks: dict[str, threading.Lock] = {}
        self._glock = threading.Lock()
        self.system = PROMPT_PATH.read_text(encoding="utf-8")

    def _lock_for(self, key):
        with self._glock:
            return self._locks.setdefault(key, threading.Lock())

    def __call__(self, media_rel: str) -> dict:
        parts = [x.strip() for x in media_rel.splitlines() if x.strip()]
        if len(parts) > 1:  # carousel: one analysis per card, combined
            cards = [self(p) for p in parts]
            errs = [c.get("error") for c in cards if c.get("error")]
            out = {"media_path": media_rel, "kind": "carousel", "card_count": len(cards),
                   "cards": [{"card": i + 1, **{k: v for k, v in c.items() if k not in ("cache_hit", "sha256")}}
                             for i, c in enumerate(cards)],
                   "cache_hit": all(c.get("cache_hit") for c in cards)}
            if errs:
                out["error"] = "; ".join(errs)
            return out
        path = self.ds.media_path(media_rel).resolve()
        if not path.exists():
            return {"media_path": media_rel, "error": "file missing"}
        sha = file_sha(path)
        out_path = self.cache_dir / "media" / f"{sha}.json"
        with self._lock_for(sha):
            if out_path.exists():
                return {**json.loads(out_path.read_text(encoding="utf-8")), "cache_hit": True}
            res = self._analyse(path, media_rel, sha)
            if "error" not in res:
                out_path.parent.mkdir(parents=True, exist_ok=True)
                out_path.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
            return {**res, "cache_hit": False}

    def _analyse(self, path: Path, rel: str, sha: str) -> dict:
        if path.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp"):
            prompt = (f"Analyse the ad image at this absolute path: {path}\n"
                      f"Dataset path: {rel}\nReturn the JSON description.")
            r = self.llm.call(purpose="media_image", system=self.system, prompt=prompt, schema=IMAGE_SCHEMA,
                              read_dirs=[str(path.parent)], case_id=f"media:{rel}", file_hashes=[sha])
            if not r["ok"]:
                return {"media_path": rel, "error": r["error"]}
            return {"media_path": rel, "sha256": sha, "kind": "image", **r["data"]}
        if path.suffix.lower() in (".mp4", ".mov", ".webm"):
            sheets, duration = self._contact_sheets(path, sha)
            if not sheets:
                return {"media_path": rel, "error": "frame extraction failed"}
            lines = [f"Video: {rel} (duration {duration:.1f} s). Sampled at 1 frame per second, no audio."]
            for i, s in enumerate(sheets):
                lines.append(f"Sheet {i + 1}: {s} — cells are seconds {9 * i} to {9 * i + 8} "
                             f"(cell k, counted from 0, is second {9 * i}+k).")
            lines.append("Read every sheet, then return the JSON description. The timeline must list every distinct shot "
                         "or scene in order, each with its mm:ss start and end and the exact on-screen text; it can never be empty.")
            r = self.llm.call(purpose="media_video", system=self.system, prompt="\n".join(lines), schema=VIDEO_SCHEMA,
                              read_dirs=[str(Path(sheets[0]).parent)], case_id=f"media:{rel}", file_hashes=[sha])
            if not r["ok"]:
                return {"media_path": rel, "error": r["error"]}
            if not r["data"].get("timeline"):
                return {"media_path": rel, "error": "video analysis returned no timeline"}
            return {"media_path": rel, "sha256": sha, "kind": "video", "duration_s": round(duration, 2), **r["data"]}
        return {"media_path": rel, "error": f"unsupported media type {path.suffix}"}

    def _contact_sheets(self, path: Path, sha: str):
        outdir = self.cache_dir / "frames" / sha
        duration = 0.0
        if shutil.which("ffprobe"):
            probe = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
                                   capture_output=True, text=True)
            try:
                duration = float(probe.stdout.strip())
            except ValueError:
                duration = 0.0
        existing = sorted(outdir.glob("sheet_*.jpg"))
        if existing:  # cached sheets need no ffmpeg, so a cached run does not depend on it
            return [str(p) for p in existing], duration
        if not shutil.which("ffmpeg"):
            return [], duration
        outdir.mkdir(parents=True, exist_ok=True)
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(path), "-an",
                        "-vf", "fps=1,scale=480:-2,tile=3x3:padding=4:color=white",
                        "-q:v", "4", str(outdir / "sheet_%03d.jpg")], capture_output=True, text=True)
        return [str(p) for p in sorted(outdir.glob("sheet_*.jpg"))], duration


def analyse_all(ds: Dataset, inspector: "MediaInspector", workers: int = 3) -> dict:
    """Pre-analyse every creative referenced in the ad catalog (cached; safe to rerun)."""
    from concurrent.futures import ThreadPoolExecutor
    paths = sorted({p.strip() for r in ds.query("SELECT media_path FROM ads_db.ads WHERE media_path <> ''")
                    for p in r["media_path"].splitlines() if p.strip()})
    with ThreadPoolExecutor(max_workers=workers) as ex:
        results = list(ex.map(inspector, paths))
    errors = {p: r.get("error") for p, r in zip(paths, results) if r.get("error")}
    return {"files": len(paths), "errors": errors}
