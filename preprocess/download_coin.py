#!/usr/bin/env python3
"""
Download only the COIN videos that ProcObject-10K uses (627 of COIN's ~11.8k).

COIN distributes annotations, not videos: the videos are YouTube uploads, which
the COIN authors' own script also fetches with a YouTube downloader. This script
does the same for the subset referenced by our QA files, using the same
yt-dlp format we used (``-f best``), and stores them as
``<output_dir>/<recipe_type>/<youtube_id>.mp4`` (the layout our ``video_path``
mirrors; prepare_videos.py finds them by id either way).

    pip install -U yt-dlp
    python preprocess/download_coin.py --output_dir /data/COIN/videos
    python preprocess/prepare_videos.py --coin /data/COIN/videos ...

YouTube removes videos over time; anything that can no longer be downloaded is
listed in ``<output_dir>/failed.txt``. The COIN authors also share a prepared copy
of the dataset on request (license form at https://coin-dataset.github.io/), which
is the way to recover deleted videos. QA about missing videos are skipped in
training and reported as errors by the benchmark.

Please respect YouTube's terms of service and the COIN license.
"""

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--qa", nargs="+",
                    default=[str(REPO / "data/training.json"), str(REPO / "data/testing.json")])
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--cookies", default=None,
                    help="cookies.txt for yt-dlp (helps with age-gated videos / rate limits)")
    ap.add_argument("--format", default="best",
                    help="yt-dlp format selector (default 'best', as used for the paper)")
    ap.add_argument("--sleep", type=float, default=2.0, help="seconds between downloads")
    args = ap.parse_args()

    if not shutil.which("yt-dlp"):
        ap.error("yt-dlp not found on PATH (pip install -U yt-dlp)")

    # video_path = coin/<recipe_type>/<youtube_id>.mp4
    wanted = {}
    for p in args.qa:
        for r in json.load(open(p, encoding="utf-8")):
            if r["source"] == "COIN":
                _, recipe, name = r["video_path"].split("/")
                wanted[Path(name).stem] = recipe
    print(f"{len(wanted)} COIN videos referenced by {', '.join(args.qa)}")

    out = Path(args.output_dir)
    failed = []
    for n, (yid, recipe) in enumerate(sorted(wanted.items()), 1):
        dst = out / recipe / f"{yid}.mp4"
        if dst.exists() and dst.stat().st_size > 0:
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        cmd = ["yt-dlp", "-f", args.format, "--merge-output-format", "mp4",
               "--sleep-interval", "3", "--max-sleep-interval", "10",
               "-o", str(dst), f"https://www.youtube.com/watch?v={yid}"]
        if args.cookies:
            cmd[1:1] = ["--cookies", args.cookies]
        ok = subprocess.run(cmd).returncode == 0 and dst.exists()
        print(f"[{n}/{len(wanted)}] {'ok    ' if ok else 'FAILED'} {yid}", flush=True)
        if not ok:
            failed.append(yid)
        time.sleep(args.sleep)

    have = sum((out / r / f"{y}.mp4").exists() for y, r in wanted.items())
    print(f"\n{have}/{len(wanted)} COIN videos present in {out}")
    if failed:
        (out / "failed.txt").write_text("\n".join(failed) + "\n")
        print(f"{len(failed)} failed -> {out / 'failed.txt'}")
    return 0 if have == len(wanted) else 1


if __name__ == "__main__":
    sys.exit(main())
