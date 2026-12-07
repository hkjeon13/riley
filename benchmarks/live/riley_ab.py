#!/usr/bin/env python3
"""Alternate two or more Riley binaries on one GPU over the same load cells.

    riley_ab.py OUT_DIR MODEL_DIR --binary base=PATH --binary cand=PATH
        --order base,cand,cand,base --cell NAME='load.py args' [--cell ...]
        [--server-args '...'] [--label-args LABEL='...'] [--port 18400]

Every (binary, repetition, cell) writes `<label>-r<i>-<cell>.json` (load.py
summary) and `.records.json` (per-request timings and output digests), so
output bytes can be compared across binaries. A failed cell stops the run.
"""
import argparse
import json
import os
import shlex
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent


def start(command, log, port, timeout=600):
    handle = log.open("wb")
    process = subprocess.Popen(command, stdout=handle, stderr=subprocess.STDOUT,
                               stdin=subprocess.DEVNULL, start_new_session=True)
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise SystemExit(f"server exited {process.returncode}; see {log}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/readyz", timeout=2) as response:
                if response.status == 200:
                    return process
        except OSError:
            time.sleep(0.2)
    stop(process)
    raise SystemExit(f"server readiness timeout; see {log}")


def stop(process, timeout=60):
    try:
        os.killpg(process.pid, signal.SIGTERM)
        process.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait()
    except ProcessLookupError:
        pass


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("--binary", action="append", required=True, help="LABEL=PATH")
    parser.add_argument("--order", required=True)
    parser.add_argument("--cell", action="append", required=True, help="NAME=load.py arguments")
    parser.add_argument("--server-args", default="")
    parser.add_argument("--label-args", action="append", default=[],
                        help="LABEL=extra server arguments for that label only")
    parser.add_argument("--port", type=int, default=18400)
    parser.add_argument("--cooldown", type=float, default=3)
    args = parser.parse_args()
    binaries = dict(item.split("=", 1) for item in args.binary)
    label_args = dict(item.split("=", 1) for item in args.label_args)
    cells = [item.split("=", 1) for item in args.cell]
    args.out.mkdir(parents=True, exist_ok=False)
    seen = {}
    for label in args.order.split(","):
        repetition = seen[label] = seen.get(label, 0) + 1
        command = [binaries[label], "serve", "--model", str(args.model), "--model-id", "m",
                   "--bind", f"127.0.0.1:{args.port}"] + shlex.split(args.server_args)
        command += shlex.split(label_args.get(label, ""))
        log = args.out / f"{label}-r{repetition}.server.log"
        print(f"== {label} r{repetition}: {' '.join(command)}", flush=True)
        process = start(command, log, args.port)
        try:
            for name, load_args in cells:
                stem = args.out / f"{label}-r{repetition}-{name}"
                load = [sys.executable, str(HERE / "load.py"), f"127.0.0.1:{args.port}", "m",
                        *shlex.split(load_args), "--out", f"{stem}.json", "--records", f"{stem}.records.json"]
                result = subprocess.run(load, capture_output=True, text=True)
                if result.returncode != 0:
                    raise SystemExit(f"{stem}: load failed\n{result.stderr[-2000:]}")
                print(f"{label} r{repetition} {name}: {result.stdout.strip()}", flush=True)
        finally:
            stop(process)
        time.sleep(args.cooldown)
    (args.out / "done").write_text(json.dumps({"order": args.order, "cells": cells}))


if __name__ == "__main__":
    main()
