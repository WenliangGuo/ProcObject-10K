# Preparing the videos

ProcObject-10K reuses videos from four public procedural-video datasets. **We do not redistribute
any video.** Each dataset has its own license and access process, so you request or download them
from their authors, then run one script that turns them into the clip set our QA files refer to.

```
upstream datasets ──▶ prepare_videos.py ──▶ data/clips/<clip_id>.mp4   (one per QA clip_id)
```

After this, `data/clips/<clip_id>.mp4` is exactly the video a QA record is about, and its `evidence`
timestamps are on that clip's timeline.

## 1. Get the source datasets

| Dataset | Used by ProcObject-10K | How to get access | What to download |
|---|---|---|---|
| **CaptainCook4D** | 207 videos · 443 clips · 1,689 QA | Public download, no application — [project page](https://captaincook4d.github.io/captain-cook/) · [downloader](https://github.com/CaptainCook4D/downloader) | GoPro videos at **360p**: `python download_gopro_data.py --data2d` → `captain_cook_4d/gopro/resolution_360p/*_360p.mp4` |
| **COIN** | 627 videos · 761 clips · 1,815 QA | Annotations are public ([coin-dataset.github.io](https://coin-dataset.github.io/), [annotations repo](https://github.com/coin-dataset/annotations)). Videos are YouTube uploads; a prepared copy is available by signing the [license agreement](https://github.com/coin-dataset/annotations/blob/master/License.docx) and emailing it to the COIN authors (address on the project page) | Only the 627 videos we use: `pip install yt-dlp`, then `python preprocess/download_coin.py --output_dir <dir>` |
| **EgoPER** | 173 videos · 463 clips · 1,696 QA | Request by email to the EgoPER authors — the required information (name, institution, advisor, position, institutional email, purpose) is listed in [EgoPER_official](https://github.com/robert80203/EgoPER_official) | The trimmed RGB videos `{task}_videos.zip` (`<task>/trim_videos/*.mp4`) for the 5 tasks: coffee, oatmeal, pinwheels, quesadilla, tea |
| **HoloAssist** | 792 videos · 1,671 clips · 5,322 QA | Public download under the CDLA-Permissive-2.0 license — [project page](https://holoassist.github.io/) | The pitch-shifted videos `video_pitch_shifted.tar` (184 GB) → `<session>/Export_py/Video_pitchshift.mp4` |

The test split alone needs 154 of these videos (294 clips); training needs the other 1,645.

Please read and comply with each dataset's license before use, and cite it (see the main README).

## 2. Cut the clips

Requires `ffmpeg` and `ffprobe` on PATH (`conda install -c conda-forge ffmpeg`); no Python
packages beyond the standard library.

```bash
# see what is found / missing first
python preprocess/prepare_videos.py --dry_run \
    --captaincook4d /data/captain_cook_4d \
    --coin          /data/COIN/videos \
    --egoper        /data/EgoPER \
    --holoassist    /data/HoloAssist/video_pitch_shifted

# then cut (about 4 min for the 294 test clips on 32 cores; ~43 GB for all 3,338)
python preprocess/prepare_videos.py --num_workers 16 \
    --captaincook4d /data/captain_cook_4d \
    --coin          /data/COIN/videos \
    --egoper        /data/EgoPER \
    --holoassist    /data/HoloAssist/video_pitch_shifted
```

- **Your folder layout does not matter.** Each video is found by file name anywhere under the folder
  you pass (HoloAssist by `<session>/Export_py/Video_pitchshift.mp4`, COIN by YouTube id).
- **Pass only what you have.** Training skips QA whose clip is missing; the benchmark records them
  as errors and retries them once the clips exist. `--missing_list missing.txt` writes the missing
  source videos to a file.
- **Only one split?** `--qa data/testing.json` cuts just the 294 test clips.
- **Resumable.** Re-running skips finished clips; an interrupted clip is never mistaken for a
  finished one.
- **Checked.** Every clip's duration is compared with its QA window via ffprobe at the end.
- `data/clips/clips_index.json` maps each `clip_id` back to its source video and window.

Clips are cut with the exact ffmpeg command that produced our training data (input seeking +
libx264/aac re-encode). We checked this script against the clips the paper models were trained on:
with the same ffmpeg build (6.1.1) they are **byte-identical**; other ffmpeg versions may encode
slightly differently but cut the same time window. Do not switch to stream copy (`-c copy`): it cuts
at keyframes and would shift every evidence timestamp.

## Notes

- **CaptainCook4D must be the 360p GoPro version** — clip windows are in seconds, so another
  resolution would still line up in time, but the reported models were trained and evaluated on 360p.
- **COIN videos are re-downloaded from YouTube**, so a few may have been taken down, and YouTube may
  serve a different encoding than the one we got. Timestamps are unaffected; pixels can differ
  slightly. The prepared copy from the COIN authors avoids both.
- **Alternative without clips.** The benchmark can also read the full source videos and seek to each
  window (`--video_root`, see `benchmark/README.md`); training always uses the clips.
