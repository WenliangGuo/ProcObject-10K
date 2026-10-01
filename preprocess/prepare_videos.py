#!/usr/bin/env python3
"""
Turn the four upstream video corpora into the ProcObject-10K clip set.

Every QA record carries a ``clip_id`` and a ``[clip_start, clip_end]`` window
inside one source video. This script finds each source video inside the dataset
folders you downloaded, cuts every unique window once, and writes

    data/clips/<clip_id>.mp4     one clip per clip_id  (3,338 for all QA; 294 for the test split)
    data/clips/clips_index.json  clip_id -> source, video_path, window, duration

so that ``data/clips/<clip_id>.mp4`` is exactly the video a QA record is about,
and its ``evidence`` (seconds relative to ``clip_start``) is on the clip timeline.

    python preprocess/prepare_videos.py \\
        --captaincook4d /data/captain_cook_4d \\
        --coin          /data/COIN/videos \\
        --egoper        /data/EgoPER \\
        --holoassist    /data/HoloAssist/video_pitch_shifted

Pass only the corpora you have; QA from the others is reported as missing. Your
folder layout does not have to match ours: each video is located by its file
name (for HoloAssist, by ``<session>/Export_py/Video_pitchshift.mp4``) anywhere
under the folder you give.

Clips are cut with the same ffmpeg command used to build our training data
(frame-accurate re-encode, libx264 + aac). Re-running skips finished clips, so an
interrupted run can simply be restarted. ``--dry_run`` only reports what is
found and missing. Requires ffmpeg / ffprobe on PATH.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Tuple

REPO = Path(__file__).resolve().parents[1]
VIDEO_EXTS = {".mp4", ".mkv", ".webm", ".mov", ".avi"}

# `source` field in the QA files -> CLI flag / video_path prefix
SOURCES = {
    "CaptainCook4D": "captaincook4d",
    "COIN": "coin",
    "EgoPER": "egoper",
    "HoloAssist": "holoassist",
}


def match_key(source: str, path: str) -> str:
    """Name used to find a source video regardless of the local folder layout."""
    parts = Path(path).parts
    if source == "HoloAssist":           # every file is .../<session>/Export_py/Video_pitchshift.mp4
        return "/".join(parts[-3:])
    if source == "COIN":                 # <youtube_id>.<ext>; yt-dlp may not produce .mp4
        return Path(parts[-1]).stem
    return parts[-1]                     # CaptainCook4D / EgoPER file names are unique


def index_root(source: str, root: str) -> Dict[str, List[str]]:
    """Walk one corpus folder once and map match_key -> all files with that key."""
    found: Dict[str, List[str]] = defaultdict(list)
    for dirpath, _, files in os.walk(root, followlinks=True):
        for name in files:
            if Path(name).suffix.lower() in VIDEO_EXTS:
                full = os.path.join(dirpath, name)
                found[match_key(source, full)].append(full)
    return found


def load_records(paths: List[str]) -> List[dict]:
    return [r for p in paths for r in json.load(open(p, encoding="utf-8"))]


def ffprobe_duration(path: str) -> Optional[float]:
    try:
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration",
             "-of", "default=nw=1:nk=1", path],
            check=True, capture_output=True, text=True, timeout=60).stdout.strip()
        return float(out)
    except Exception:
        return None


def cut(job: Tuple[str, str, float, float, str]) -> Tuple[str, str, str]:
    """Cut one clip. Returns (clip_id, status, message), status in {ok, skip, failed}."""
    cid, src, start, end, out_dir = job
    dst = os.path.join(out_dir, f"{cid}.mp4")
    if os.path.exists(dst) and os.path.getsize(dst) > 0:
        return cid, "skip", ""
    tmp = os.path.join(out_dir, f".{cid}.partial.mp4")
    # Identical to the command that produced the clips our models were trained on:
    # input seeking + re-encode, so the clip starts exactly at clip_start (stream
    # copy would cut at a keyframe and shift every evidence timestamp).
    cmd = ["ffmpeg", "-y", "-ss", str(start), "-i", src, "-t", str(max(0.05, end - start)),
           "-c:v", "libx264", "-c:a", "aac", "-loglevel", "error", tmp]
    try:
        subprocess.run(cmd, check=True, capture_output=True, timeout=1800)
    except subprocess.CalledProcessError as e:
        if os.path.exists(tmp):
            os.remove(tmp)
        return cid, "failed", (e.stderr or b"").decode("utf-8", "replace").strip()[-300:]
    except subprocess.TimeoutExpired:
        if os.path.exists(tmp):
            os.remove(tmp)
        return cid, "failed", "ffmpeg timed out"
    if not os.path.exists(tmp) or os.path.getsize(tmp) == 0:
        if os.path.exists(tmp):
            os.remove(tmp)
        return cid, "failed", "ffmpeg produced an empty file"
    os.replace(tmp, dst)
    return cid, "ok", ""


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--qa", nargs="+",
                    default=[str(REPO / "data/training.json"), str(REPO / "data/testing.json")],
                    help="QA file(s) whose clips to build (default: both splits)")
    for src, flag in SOURCES.items():
        ap.add_argument(f"--{flag}", default=None, metavar="DIR",
                        help=f"folder containing the downloaded {src} videos")
    ap.add_argument("--video_root", default=None,
                    help="alternative to the four flags: one folder laid out exactly like the "
                         "QA `video_path` (<video_root>/<source>/...)")
    ap.add_argument("--output_dir", default=str(REPO / "data/clips"))
    ap.add_argument("--num_workers", type=int, default=8, help="parallel ffmpeg processes")
    ap.add_argument("--dry_run", action="store_true",
                    help="only report which source videos are found / missing")
    ap.add_argument("--missing_list", default=None,
                    help="write the `video_path` of every missing source video to this file")
    ap.add_argument("--no_verify", action="store_true",
                    help="skip the ffprobe duration check of the finished clips")
    args = ap.parse_args()

    roots = {src: getattr(args, flag) for src, flag in SOURCES.items()}
    if not args.video_root and not any(roots.values()):
        ap.error("give at least one of --captaincook4d/--coin/--egoper/--holoassist, or --video_root")
    for tool in ("ffmpeg", "ffprobe"):
        if not args.dry_run and not shutil.which(tool):
            ap.error(f"{tool} not found on PATH")

    # ── unique clips ──────────────────────────────────────────────────────────
    records = load_records(args.qa)
    clips: Dict[str, dict] = {}
    for r in records:
        c = clips.setdefault(r["clip_id"], {
            "source": r["source"], "video_path": r["video_path"],
            "clip_start": r["clip_start"], "clip_end": r["clip_end"],
            "duration": round(r["clip_end"] - r["clip_start"], 3), "num_qa": 0})
        c["num_qa"] += 1
    videos = defaultdict(set)
    for c in clips.values():
        videos[c["source"]].add(c["video_path"])
    print(f"{len(records)} QA -> {len(clips)} clips from "
          f"{sum(len(v) for v in videos.values())} source videos")

    # ── locate source videos ─────────────────────────────────────────────────
    resolved: Dict[str, str] = {}
    for src in SOURCES:
        need = videos.get(src, set())
        if not need:
            continue
        if roots[src]:
            print(f"  indexing {src} under {roots[src]} ...", flush=True)
            idx = index_root(src, roots[src])
            for vp in need:
                hits = idx.get(match_key(src, vp), [])
                if len(hits) > 1:
                    print(f"    WARNING: {len(hits)} files match {vp}; using {hits[0]}")
                if hits:
                    resolved[vp] = hits[0]
        elif args.video_root:
            for vp in need:
                p = os.path.join(args.video_root, vp)
                if os.path.exists(p):
                    resolved[vp] = p
        n_found = sum(vp in resolved for vp in need)
        print(f"  {src:<14} {n_found:>4}/{len(need):<4} videos found")

    missing = sorted(vp for vs in videos.values() for vp in vs if vp not in resolved)
    if missing:
        print(f"\n{len(missing)} source videos not found, e.g.:")
        for vp in missing[:5]:
            print(f"  {vp}")
        if args.missing_list:
            Path(args.missing_list).write_text("\n".join(missing) + "\n")
            print(f"full list -> {args.missing_list}")
    jobs_clips = {cid: c for cid, c in clips.items() if c["video_path"] in resolved}
    print(f"{len(jobs_clips)}/{len(clips)} clips can be built")
    if args.dry_run:
        return 0

    # ── cut ──────────────────────────────────────────────────────────────────
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    jobs = [(cid, resolved[c["video_path"]], float(c["clip_start"]), float(c["clip_end"]),
             str(out_dir)) for cid, c in jobs_clips.items()]
    counts = defaultdict(int)
    failures = []
    with ProcessPoolExecutor(max_workers=args.num_workers) as pool:
        for n, fut in enumerate(as_completed([pool.submit(cut, j) for j in jobs]), 1):
            cid, status, msg = fut.result()
            counts[status] += 1
            if status == "failed":
                failures.append((cid, msg))
            if n % 100 == 0 or n == len(jobs):
                print(f"  {n}/{len(jobs)}  cut={counts['ok']} cached={counts['skip']} "
                      f"failed={counts['failed']}", flush=True)
    for cid, msg in failures[:10]:
        print(f"  FAILED {cid} ({jobs_clips[cid]['video_path']}): {msg}")

    # ── verify + index ───────────────────────────────────────────────────────
    present = {cid: c for cid, c in clips.items() if (out_dir / f"{cid}.mp4").exists()}
    bad = []
    if not args.no_verify:
        print("verifying clip durations with ffprobe ...", flush=True)
        with ProcessPoolExecutor(max_workers=args.num_workers) as pool:
            durs = dict(zip(present, pool.map(
                ffprobe_duration, [str(out_dir / f"{cid}.mp4") for cid in present])))
        for cid, d in durs.items():
            present[cid]["clip_duration_s"] = d
            # clips end on the last frame before clip_end, so allow a few frames of slack
            if d is None or abs(d - present[cid]["duration"]) > 0.5:
                bad.append((cid, d, present[cid]["duration"]))
        for cid, d, want in bad[:10]:
            print(f"  DURATION MISMATCH {cid}: got {d}, expected {want:.3f} — delete it and re-run")
    index_path = out_dir / "clips_index.json"  # merged with earlier runs (e.g. --qa testing.json first)
    index = json.load(open(index_path)) if index_path.exists() else {}
    index.update(present)
    with open(index_path, "w", encoding="utf-8") as f:
        json.dump(index, f, indent=1)

    print(f"\n{len(present)}/{len(clips)} clips present in {out_dir}"
          f"{'' if args.no_verify else f', {len(bad)} with a duration mismatch'}")
    ok = len(present) == len(clips) and not failures and not bad
    if not ok:
        print("Not complete: training skips QA whose clip is missing; the benchmark reports "
              "them as errors.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
