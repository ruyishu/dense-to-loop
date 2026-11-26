"""Batched teacher generation with vLLM.

Same prompt construction and quality gate as gen_responses.py, but the
teacher runs through vLLM so a pool of tens of thousands of prompts is
cheap. Rows may carry a reference ``answer``; with ``--score`` the script
also grades the generations so a pool can double as a teacher baseline.
"""

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dense_to_loop.data import prompt_ids, read_jsonl, write_jsonl


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--teacher", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--max-new", type=int, default=1024)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--chunk", type=int, default=1000)
    parser.add_argument("--thinking", action="store_true")
    parser.add_argument("--score", action="store_true")
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    args = parser.parse_args()

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    tokenizer = AutoTokenizer.from_pretrained(args.teacher)
    rows = read_jsonl(args.data)[args.offset:(args.offset + args.limit) if args.limit else None]
    if not rows:
        raise ValueError("No rows selected")

    vocab = tokenizer.get_vocab()
    eos = sorted({tokenizer.eos_token_id} | {vocab[name] for name in ("<|im_end|>", "<|endoftext|>") if name in vocab})
    prompts = [prompt_ids(tokenizer, row["prompt"], args.thinking) for row in rows]

    llm = LLM(model=args.teacher, tokenizer=args.teacher, dtype="bfloat16",
              max_model_len=args.max_model_len,
              gpu_memory_utilization=args.gpu_memory_utilization)
    sampling = SamplingParams(temperature=0.0, max_tokens=args.max_new, stop_token_ids=eos)

    started = time.perf_counter()
    tokens = ended = boxed = graded = 0
    for start in range(0, len(rows), args.chunk):
        stop = min(start + args.chunk, len(rows))
        outputs = llm.generate(prompts=[{"prompt_token_ids": ids} for ids in prompts[start:stop]],
                               sampling_params=sampling, use_tqdm=False)
        for row, output in zip(rows[start:stop], outputs):
            completion = output.outputs[0]
            row["response"] = completion.text
            row["answer_tokens"] = len(completion.token_ids)
            row["ended"] = completion.finish_reason == "stop"
            tokens += len(completion.token_ids)
            ended += int(row["ended"])
            boxed += int("\\boxed" in completion.text)
            if args.score:
                from dense_to_loop.eval import correct_answer
                row["correct"] = correct_answer(completion.text, str(row.get("answer", "")))
                graded += int(row["correct"])
        write_jsonl(args.output, rows)
        seconds = time.perf_counter() - started
        print(json.dumps({"done": stop, "of": len(rows), "answer_tokens": tokens,
                          "tokens_per_second": round(tokens / seconds, 1),
                          "eos_rate": round(ended / stop, 4),
                          "boxed_rate": round(boxed / stop, 4)}), flush=True)

    quality = {"rows": len(rows), "thinking": args.thinking, "max_new": args.max_new,
               "eos_rate": round(ended / len(rows), 4), "boxed_rate": round(boxed / len(rows), 4),
               "mean_answer_tokens": round(tokens / len(rows), 1),
               "wall_seconds": round(time.perf_counter() - started, 1)}
    if args.score:
        quality["accuracy"] = round(graded / len(rows), 4)
    Path(args.output).with_suffix(".quality.json").write_text(json.dumps(quality, indent=2), encoding="utf-8")
    print("QUALITY " + json.dumps(quality), flush=True)


if __name__ == "__main__":
    main()
