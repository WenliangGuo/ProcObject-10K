"""
Run a model on ProcObject-10K QA and write <output_dir>/<model>_predictions.json.

    # open-source VLM served by vLLM (see scripts/run_sharded.sh for multi-GPU)
    python benchmark/run_inference.py --model_type vllm --model_name Qwen/Qwen3-VL-4B-Instruct \
        --api_base http://localhost:8000/v1

    # API models (OPENAI_API_KEY / ANTHROPIC_API_KEY / GOOGLE_API_KEY)
    python benchmark/run_inference.py --model_type gpt --model_name gpt-5.4-mini

    # blind baselines: a text-only LLM, or an API model with --blind
    python benchmark/run_inference.py --model_type text_llm --model_name Qwen/Qwen3-30B-A3B-Instruct-2507 \
        --api_base http://localhost:8000/v1
    python benchmark/run_inference.py --model_type gpt --model_name gpt-5.4-mini --blind

Videos are read from data/clips/<clip_id>.mp4 (preprocess/prepare_videos.py), or
from the full source videos with --video_root. Re-running resumes.
"""

import argparse
import os
import sys

BENCH_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BENCH_DIR)

from models.runners import ClaudeRunner, GeminiRunner, GPTRunner, TextLLMRunner, VLLMRunner  # noqa: E402

MODEL_TYPES = ("vllm", "gpt", "gemini", "claude", "text_llm")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model_type", required=True, choices=MODEL_TYPES)
    ap.add_argument("--model_name", required=True,
                    help="model id (for vllm / text_llm: the served model name)")
    ap.add_argument("--data_file", default=os.path.join(os.path.dirname(BENCH_DIR), "data", "testing.json"))
    ap.add_argument("--output_dir", default=os.path.join(BENCH_DIR, "pred_results"))
    ap.add_argument("--num_frames", type=int, default=64,
                    help="frames per clip: 64 for the baselines, 48 for our fine-tuned model")
    ap.add_argument("--api_base", default="http://localhost:8000/v1", help="vLLM server (vllm, text_llm)")
    ap.add_argument("--max_tokens", type=int, default=1024)
    ap.add_argument("--batch_size", type=int, default=8, help="questions about one clip sent concurrently")
    ap.add_argument("--blind", action="store_true", help="question only, no frames (text_llm is always blind)")
    ap.add_argument("--clip_dir", default=None,
                    help="folder of <clip_id>.mp4 (default: $PROCOBJECT_CLIP_DIR, then data/clips)")
    ap.add_argument("--video_root", default=None,
                    help="read the full source videos instead, laid out like the QA video_path "
                         "(<video_root>/<source>/...) (env: PROCOBJECT_VIDEO_ROOT)")
    ap.add_argument("--no_resume", action="store_true")
    args = ap.parse_args()

    if args.model_type == "vllm":
        runner = VLLMRunner(args.model_name, args.num_frames, args.api_base, args.max_tokens)
    elif args.model_type == "text_llm":
        runner = TextLLMRunner(args.model_name, args.api_base, args.max_tokens)
    else:
        cls = {"gpt": GPTRunner, "gemini": GeminiRunner, "claude": ClaudeRunner}[args.model_type]
        runner = cls(args.model_name, args.num_frames, args.max_tokens)

    blind = args.blind or args.model_type == "text_llm"
    runner.blind = blind
    prompt = os.path.join(BENCH_DIR, "prompts", "system_prompt_blind.txt" if blind else "system_prompt.txt")
    if blind:  # a blind run must never overwrite a sighted one
        runner.output_name += "_blind"

    print(f"model: {args.model_name} ({args.model_type}){' [blind]' if blind else ''}, "
          f"frames: {0 if blind else args.num_frames}, data: {args.data_file}")
    runner.run(data_path=args.data_file, output_dir=args.output_dir, system_prompt_path=prompt,
               resume=not args.no_resume, batch_size=args.batch_size,
               video_root=args.video_root, clip_dir=args.clip_dir)


if __name__ == "__main__":
    main()
