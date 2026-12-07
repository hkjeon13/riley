#!/usr/bin/env python3
"""Compare per-request output digests and summaries of a riley_ab.py run.

    riley_ab_digests.py OUT_DIR

For every cell, every run (binary and repetition) must match the first run on
each request's output SHA-256 (requests are matched by index). Prints the mean
of each binary's summaries per cell and exits nonzero on any mismatch.
"""
import collections
import json
import statistics
import sys
from pathlib import Path

METRICS = ("output_tok_s", "ttft_p50_ms", "ttft_p95_ms", "tpot_p50_ms", "itl_p99_ms", "e2e_p50_ms")


def main():
    out = Path(sys.argv[1])
    digests = collections.defaultdict(dict)
    metrics = collections.defaultdict(lambda: collections.defaultdict(lambda: collections.defaultdict(list)))
    for path in sorted(out.glob("*-r*-*.records.json")):
        label, rest = path.name.split("-r", 1)
        repetition, cell = rest[: -len(".records.json")].split("-", 1)
        digests[cell][f"{label}-r{repetition}"] = {
            row["request_index"]: row["output_sha256"] for row in json.loads(path.read_text())}
        summary = json.loads(path.with_name(path.name.replace(".records.json", ".json")).read_text())
        for metric in METRICS:
            metrics[cell][label][metric].append(summary[metric])
    failed = False
    for cell, runs in digests.items():
        names = sorted(runs)
        reference = runs[names[0]]
        bad = {}
        for name, run in runs.items():
            count = sum(reference.get(index) != digest for index, digest in run.items())
            count += abs(len(run) - len(reference))
            if count:
                bad[name] = count
        failed |= bool(bad) or not reference
        status = "identical" if not bad else f"MISMATCH {bad}"
        print(f"{cell}: {len(reference)} requests x {len(runs)} runs, outputs {status} (vs {names[0]})")
        for label, values in metrics[cell].items():
            print(f"    {label:6s}", "  ".join(f"{metric}={statistics.mean(values[metric]):.2f}" for metric in METRICS))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
