# ProcObject-10K annotations

| file | QA | videos | clips | content |
|---|---|---|---|---|
| `training.json` | 9,472 | 1,645 | 3,044 | training split, a JSON list |
| `testing.json` | 1,050 | 154 | 294 | test split (the benchmark), a JSON list |

**10,522** grounded, open-ended VideoQA pairs · **1,799** source videos · **3,338** clips (64 h;
72.3 s per question on average — the paper's 211 h sums the clip length over all questions) ·
**137** tasks · **9** domains · egocentric + exocentric.
The split is **video-disjoint**: no source video contributes QA to both files.

Videos are not included. See [`../preprocess/README.md`](../preprocess/README.md) to obtain them and
build `data/clips/<clip_id>.mp4`.

## Record format

```json
{
  "id": 440,
  "clip_id": "4afee2fd12de",
  "source": "CaptainCook4D",
  "domain": "Cooking & Food",
  "task": "Pinwheels",
  "video_path": "captaincook4d/resolution_360p/10_26_360p.mp4",
  "clip_start": 171.001,
  "clip_end": 258,
  "qa_type": "Object State Evolution",
  "reasoning": "Multi-hop Reasoning",
  "question": "How does the state of the tortilla roll change from the start of the sequence until the end?",
  "answer": "The tortilla roll starts as a single rolled tortilla on a plate. Toothpicks are inserted to secure the roll, the ends are trimmed, and then the roll is sliced into multiple pieces using dental floss, resulting in several pinwheel slices.",
  "evidence": [[0, 36], [43, 53], [77, 87]]
}
```

| field | meaning |
|---|---|
| `id` | unique QA id (int) |
| `clip_id` | the clip this QA is about — `data/clips/<clip_id>.mp4` after preprocessing. Several QA share one clip. |
| `source` | upstream dataset: `CaptainCook4D`, `COIN`, `EgoPER`, `HoloAssist` |
| `domain`, `task` | one of 9 domains and 137 tasks |
| `video_path` | source video, as `<source>/<path inside that dataset>` |
| `clip_start`, `clip_end` | the clip window inside the source video, in seconds |
| `qa_type` | one of the five reasoning types below |
| `reasoning` | temporal-search pattern: `Multi-hop Reasoning` or `Needle-in-a-Haystack` |
| `question`, `answer` | open-ended question and reference answer |
| `evidence` | list of `[start, end]` intervals in **seconds relative to `clip_start`** (i.e. on the clip timeline) that support the answer |

A model is asked for both parts — an answer and its evidence intervals — and they are scored
separately (answering vs. temporal grounding).

## QA types

| `qa_type` | asks about | train | test | all |
|---|---|---:|---:|---:|
| Precondition Grounding | what state an object had to reach before a step | 2,024 | 210 | 2,234 |
| Object State Evolution | how an object's state changes across steps | 2,312 | 210 | 2,522 |
| Counterfactual Reasoning | what would happen to an object if a step were skipped or done differently | 2,466 | 210 | 2,676 |
| Mistake Recognition | what went wrong with an object, and why it is a mistake | 1,133 | 210 | 1,343 |
| Readiness Assessment | whether an object is ready for the next step, and which visible cues show it | 1,537 | 210 | 1,747 |

The test split is balanced at 210 questions per type; training keeps the natural distribution.

## Reasoning (temporal-search pattern)

Orthogonal to the QA type, every question is labeled by how its evidence is spread over the clip:

| `reasoning` | evidence | train | test | all |
|---|---|---:|---:|---:|
| Multi-hop Reasoning | two or more intervals, or one interval longer than 55 s, to be combined across the clip (test: 2.25 intervals spanning 63.4 s of an 81.3 s clip on average) | 5,810 | 614 | 6,424 |
| Needle-in-a-Haystack | a single interval of at most 55 s inside a longer clip (test: 17.9 s in a 68.9 s clip on average) | 3,662 | 436 | 4,098 |

The rule is exact: a QA is Needle-in-a-Haystack iff its evidence is one interval with
`end − start ≤ 55 s`, otherwise Multi-hop Reasoning.

Needle-in-a-Haystack is the harder pattern for every model in the paper.

> **Coming from the earlier Hugging Face release?** It had a `difficulty` field (`easy`/`hard`) and
> short `qa_type` codes. They map as `easy` → Multi-hop Reasoning, `hard` → Needle-in-a-Haystack, and
> `backward` / `forward` / `counterfact` / `mistake` / `readiness` → Precondition Grounding / Object
> State Evolution / Counterfactual Reasoning / Mistake Recognition / Readiness Assessment. Questions,
> answers, windows and evidence are unchanged; `evidence_count` / `evidence_span_s` were dropped
> (compute them from `evidence`), and `video_path` lost its redundant `videos/<source>/videos/` prefix.

## Sources

| source | view | QA | videos | clips |
|---|---|---:|---:|---:|
| HoloAssist | egocentric | 5,322 | 792 | 1,671 |
| COIN | exocentric | 1,815 | 627 | 761 |
| EgoPER | egocentric | 1,696 | 173 | 463 |
| CaptainCook4D | egocentric | 1,689 | 207 | 443 |

## Loading

```python
import json
train = json.load(open("data/training.json"))
test = json.load(open("data/testing.json"))

needle = [q for q in test if q["reasoning"] == "Needle-in-a-Haystack"]   # 436
video = f"data/clips/{test[0]['clip_id']}.mp4"                           # after preprocessing
```

or with 🤗 Datasets:

```python
from datasets import load_dataset
ds = load_dataset("json", data_files={"train": "data/training.json", "test": "data/testing.json"})
```

## Notes

- Evidence bounds are whole seconds while `clip_end` is a float, so for 14.5% of QA an interval
  ends past the clip end (median 0.3 s, up to 11 s), and 11 QA have an interval starting at or after
  it. 39 QA contain a zero-length interval `[t, t]`. The reported metrics use the intervals exactly
  as released.
- QA were generated by a VLM from the upstream action annotations and sparse frames, filtered by a
  text-only LLM (to drop questions answerable without the video) and a VLM evidence check, and then
  reviewed and corrected twice by human annotators. See the paper, Sec. 3.1.

## License

The annotations are released under **CC BY-NC 4.0**. The videos remain under the licenses of their
source datasets.
