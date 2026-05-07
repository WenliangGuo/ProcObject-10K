"""
Unified inference entry point.

Dispatches to the correct model runner based on --model_type.

Usage:
    # Open-source models (via vLLM server)
    python run_inference.py \
        --model_type qwen3_vl \
        --model_name Qwen/Qwen3-VL-8B-Instruct \
        --data_file Object10K_dataset/testing.json \
        --api_base http://localhost:8000/v1

    # Closed-source models (via API)
    python run_inference.py \
        --model_type gpt \
        --model_name gpt-5.4-mini \
        --data_file Object10K_dataset/testing.json
"""

import argparse
import os
import sys


MODEL_TYPES = {
    "qwen3_vl": "models.run_qwen3_vl",
    "internvl3_5": "models.run_internvl3_5",
    "llava_ov": "models.run_llava_ov",
    "gpt": "models.run_gpt",
    "gemini": "models.run_gemini",
    "claude": "models.run_claude",
    "text_llm": "models.run_text_llm",
}

# Default model names for convenience
DEFAULT_MODELS = {
    "qwen3_vl": "Qwen/Qwen3-VL-8B-Instruct",
    "internvl3_5": "OpenGVLab/InternVL3_5-8B",
    "llava_ov": "lmms-lab/llava-onevision-qwen2-7b-ov-hf",
    "gpt": "gpt-5.4-mini",
    "gemini": "gemini-3.1-flash-lite-preview",
    "claude": "claude-sonnet-4-6",
}


def main():
    parser = argparse.ArgumentParser(
        description="Run benchmark inference for a specified model",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=f"Available model types: {', '.join(MODEL_TYPES.keys())}",
    )
    parser.add_argument("--model_type", type=str, required=True, choices=MODEL_TYPES.keys())
    parser.add_argument("--model_name", type=str, default=None, help="Model name/ID (uses default if omitted)")
    parser.add_argument("--data_file", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default="results")
    parser.add_argument("--num_frames", type=int, default=64)
    parser.add_argument("--batch_size", type=int, default=8,
                        help="Concurrent questions per video clip (default: 8)")
    parser.add_argument("--api_base", type=str, default="http://localhost:8000/v1",
                        help="vLLM API base URL (for open-source models)")
    parser.add_argument("--max_tokens", type=int, default=1024)
    parser.add_argument("--system_prompt", type=str, default=None)
    parser.add_argument("--no_resume", action="store_true")
    parser.add_argument("--blind", action="store_true",
                        help="Blind mode: skip frame extraction; question-only inference.")
    args = parser.parse_args()

    model_name = args.model_name or DEFAULT_MODELS[args.model_type]
    model_type = args.model_type

    # Build runner based on type
    if model_type == "qwen3_vl":
        from models.run_qwen3_vl import Qwen3VLRunner
        runner = Qwen3VLRunner(model_name, args.num_frames, args.api_base, args.max_tokens)
    elif model_type == "internvl3_5":
        from models.run_internvl3_5 import InternVL35Runner
        runner = InternVL35Runner(model_name, args.num_frames, args.api_base, args.max_tokens)
    elif model_type == "llava_ov":
        from models.run_llava_ov import LlavaOVRunner
        runner = LlavaOVRunner(model_name, args.num_frames, args.api_base, args.max_tokens)
    elif model_type == "gpt":
        from models.run_gpt import GPTRunner
        runner = GPTRunner(model_name, args.num_frames, args.max_tokens)
    elif model_type == "gemini":
        from models.run_gemini import GeminiRunner
        runner = GeminiRunner(model_name, args.num_frames, args.max_tokens)
    elif model_type == "claude":
        from models.run_claude import ClaudeRunner
        runner = ClaudeRunner(model_name, args.num_frames, args.max_tokens)
    elif model_type == "text_llm":
        from models.run_text_llm import TextLLMRunner
        runner = TextLLMRunner(model_name, args.api_base, args.max_tokens)

    # Apply --blind to API/VL runners (text_llm is always blind).
    if args.blind and model_type != "text_llm":
        runner.blind = True

    # Default system prompt for blind mode → blind prompt unless overridden.
    is_blind = args.blind or model_type == "text_llm"
    if args.system_prompt is None and is_blind:
        args.system_prompt = os.path.join(os.path.dirname(__file__), "system_prompt_blind.txt")

    # Append "_blind" suffix to output filename so blind preds don't clobber sighted ones.
    # NOTE: only output_name is suffixed; model_name (used as API ID) stays unchanged.
    if is_blind and not runner.output_name.endswith("_blind"):
        runner.output_name = runner.output_name + "_blind"

    print(f"Model:      {model_name}")
    print(f"Type:       {model_type}")
    print(f"Data:       {args.data_file}")
    print(f"Frames:     {args.num_frames}")
    print(f"Batch size: {args.batch_size}")
    print()

    runner.run(
        data_path=args.data_file,
        output_dir=args.output_dir,
        system_prompt_path=args.system_prompt,
        resume=not args.no_resume,
        batch_size=args.batch_size,
    )


if __name__ == "__main__":
    main()
