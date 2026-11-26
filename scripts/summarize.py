"""Collect evaluation summaries into one markdown table."""

import json
import sys
from pathlib import Path

ORDER = ["loop-init", "loop-sft", "loop-offline-kd", "loop-opd", "dense-sft", "dense-opd"]


def main():
    reports = Path(sys.argv[1])
    output = Path(sys.argv[2])
    rows = {}
    for path in sorted(reports.glob("*.summary.json")):
        name = path.name[: -len(".jsonl.summary.json")]
        rows[name] = json.loads(path.read_text(encoding="utf-8"))

    def split(name):
        for base in ORDER:
            if name.startswith(base):
                rest = name[len(base):].strip("-")
                return base, rest or "base"
        return name, ""

    lines = ["# dense-to-loop pilot", "",
             "| run | suite | questions | accuracy | truncation | ended | boxed | mean output tokens | wall min |",
             "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for name in sorted(rows, key=lambda x: (ORDER.index(split(x)[0]) if split(x)[0] in ORDER else 99, x)):
        data = rows[name]
        base, tag = split(name)
        lines.append(f"| {base} {tag} | {name.split('-')[-1]} | {data['questions']} | "
                     f"{data['accuracy']:.3f} | {data['truncation_rate']:.2f} | "
                     f"{data.get('ended_rate', float('nan')):.2f} | {data.get('boxed_rate', float('nan')):.2f} | "
                     f"{data['mean_output_tokens']:.0f} | {data['wall_seconds_including_grading'] / 60:.1f} |")
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
