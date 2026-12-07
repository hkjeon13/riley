#!/usr/bin/env python3
"""Riley/vLLM table from a compare.py evidence dir: mean of each engine's runs."""
import collections, glob, json, os, statistics, sys
d = sys.argv[1]
runs = collections.defaultdict(lambda: collections.defaultdict(list))
for f in glob.glob(f"{d}/*.json"):
    name = os.path.basename(f)[:-5]
    if name == "run" or "-" not in name: continue
    tag, cell = name.split("-", 1)
    runs[cell][tag[0]].append(json.load(open(f)))
metrics = [("output_tok_s", "tok/s", True), ("ttft_p50_ms", "TTFT50", False), ("ttft_p95_ms", "TTFT95", False),
           ("tpot_p50_ms", "TPOT50", False), ("e2e_p50_ms", "E2E50", False)]
print("| cell | " + " | ".join(f"{label} R/V (ratio)" for _, label, _ in metrics) + " |")
print("|---|" + "---:|" * len(metrics))
for cell in sorted(runs):
    r, v = runs[cell]["r"], runs[cell]["v"]
    if not r or not v: continue
    row = []
    for key, label, higher in metrics:
        a, b = statistics.mean(x[key] for x in r), statistics.mean(x[key] for x in v)
        row.append(f"{a:.1f} / {b:.1f} ({a/b:.2f})")
    print(f"| {cell} | " + " | ".join(row) + " |")
