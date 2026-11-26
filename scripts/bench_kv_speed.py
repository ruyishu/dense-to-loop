"""Benchmark per-token KV cache size and decode throughput across dense, loop, and KV-shared configs."""

import argparse
import json
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dense_to_loop.model import FixedDepthQwen

KV20 = [0, 1, 2, 3, 3, 5, 6, 7, 7, 9, 10, 11, 12, 13, 14, 15, 15, 17, 18, 19, 20, 21, 21, 21, 21, 21, 21, 27]
KV18 = [0, 1, 1, 1, 1, 5, 6, 7, 7, 9, 10, 11, 12, 13, 14, 15, 15, 17, 18, 19, 20, 21, 21, 21, 21, 21, 21, 27]
KV14 = [0, 1, 1, 1, 1, 5, 6, 6, 6, 9, 10, 11, 11, 11, 14, 15, 15, 17, 18, 19, 20, 21, 21, 21, 21, 21, 21, 21]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen3-1.7B")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--prompt-len", type=int, default=256)
    parser.add_argument("--gen-len", type=int, default=128)
    parser.add_argument("--output", default="reports/bench_kv_speed.json")
    args = parser.parse_args()

    configs = [
        ("dense-28", False, None, 0, False, "avg", [1]),
        ("fix-loop-28-ls14", True, None, 14, True, "last", [1, 2]),
        ("kvshare-20-dense", False, KV20, 0, False, "avg", [1]),
        ("kvshare-20-loop14", True, KV20, 14, True, "last", [1, 2]),
        ("kvshare-18-dense", False, KV18, 0, False, "avg", [1]),
        ("kvshare-18-loop14", True, KV18, 14, True, "last", [1, 2]),
        ("kvshare-14-dense", False, KV14, 0, False, "avg", [1]),
        ("kvshare-14-loop14", True, KV14, 14, True, "last", [1, 2]),
    ]

    results = []
    for name, loop, kvm, ls, nds, ro, depths in configs:
        base = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16)
        model = FixedDepthQwen(
            base,
            loop,
            [args.device],
            residual_updater=loop,
            init_gate=0.02,
            loop_start=ls,
            no_double_self=nds,
            readout=ro,
            kv_map=kvm,
        ).eval()
        for depth in depths:
            for bs in (1, 16):
                ids = torch.randint(10, 1000, (bs, args.prompt_len), device=args.device)
                torch.cuda.synchronize()
                _, past = model.states(ids[:, :32], depth=depth)
                _ = model.states(ids[:, 32:33], depth=depth, past=past)
                torch.cuda.synchronize()
                with torch.no_grad():
                    states, past = model.states(ids, depth=depth)
                    kv_bytes = sum(k.numel() * k.element_size() + v.numel() * v.element_size() for k, v in past)
                    kv_bytes_per_tok = kv_bytes / (bs * args.prompt_len)
                    tok = model.head(states[-1][:, -1:]).argmax(dim=-1)
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    for _ in range(args.gen_len - 1):
                        states, past = model.states(tok, depth=depth, past=past)
                        tok = model.head(states[-1][:, -1:]).argmax(dim=-1)
                    torch.cuda.synchronize()
                    dt = time.perf_counter() - t0
                results.append(
                    {
                        "arch": name,
                        "kv_slots": len(past),
                        "depth": depth,
                        "batch": bs,
                        "kv_kib_per_token": round(kv_bytes_per_tok / 1024, 2),
                        "decode_tok_s": round((bs * (args.gen_len - 1)) / dt, 2),
                    }
                )
                del past, states
                torch.cuda.empty_cache()
        del model, base
        torch.cuda.empty_cache()

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
