"""Add teacher reference answers to a prompt file, batched on one card.

Running the teacher once here keeps the SFT arm off the scoring service and
gives SFT and offline-KD the same target text.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dense_to_loop.data import prompt_ids, read_jsonl, write_jsonl


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--teacher", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--max-new", type=int, default=256)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--thinking", action="store_true")
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.teacher)
    tokenizer.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(args.teacher, dtype=torch.bfloat16).to(args.device).eval()
    rows = read_jsonl(args.data)
    if args.limit:
        rows = rows[:args.limit]

    vocab = tokenizer.get_vocab()
    eos = {tokenizer.eos_token_id} | {vocab[name] for name in ("<|im_end|>", "<|endoftext|>") if name in vocab}
    eos.discard(None)
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    started = time.perf_counter()
    generated = 0
    ended = boxed = 0
    for start in range(0, len(rows), args.batch):
        batch = rows[start:start + args.batch]
        prompts = [prompt_ids(tokenizer, row["prompt"], args.thinking) for row in batch]
        width = max(len(x) for x in prompts)
        ids = torch.tensor([[pad] * (width - len(x)) + x for x in prompts], device=args.device)
        mask = torch.tensor([[0] * (width - len(x)) + [1] * len(x) for x in prompts], device=args.device)
        with torch.no_grad():
            out = model.generate(input_ids=ids, attention_mask=mask, max_new_tokens=args.max_new,
                                 do_sample=False, eos_token_id=sorted(eos), pad_token_id=pad)
        for row, sequence, prompt in zip(batch, out.tolist(), prompts):
            answer = sequence[width:]
            cut = next((i for i, token in enumerate(answer) if token in eos), len(answer))
            row["response"] = tokenizer.decode(answer[:cut], skip_special_tokens=False)
            generated += cut
            ended += int(cut < len(answer))
            boxed += int("\\boxed" in row["response"])
        print(json.dumps({"done": min(start + args.batch, len(rows)), "of": len(rows),
                          "answer_tokens": generated,
                          "tokens_per_second": round(generated / (time.perf_counter() - started), 1)}), flush=True)
    write_jsonl(args.output, rows)
    # SFT and offline-KD inherit these answers verbatim, so a truncated batch
    # without \boxed{} cannot be allowed to open a training run.
    quality = {"rows": len(rows), "thinking": args.thinking, "eos_rate": round(ended / len(rows), 4),
               "boxed_rate": round(boxed / len(rows), 4),
               "mean_answer_tokens": round(generated / len(rows), 1)}
    Path(args.output).with_suffix(".quality.json").write_text(json.dumps(quality, indent=2), encoding="utf-8")
    print("QUALITY " + json.dumps(quality), flush=True)


if __name__ == "__main__":
    main()
