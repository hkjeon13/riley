#!/usr/bin/env python3
"""Start a Riley server, run one load cell, and report GPU vs wall time per decode-only iteration.
usage: hostgap.py BINARY MODEL PORT 'server args' 'load args'"""
import json, os, shlex, signal, subprocess, sys, time, urllib.request
binary, model, port, server_args, load_args = sys.argv[1:6]
cmd = [binary, "serve", "--model", model, "--model-id", "m", "--bind", f"127.0.0.1:{port}"] + shlex.split(server_args)
p = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
def get(path):
    with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=5) as r:
        return json.loads(r.read())
try:
    for _ in range(600):
        try:
            if urllib.request.urlopen(f"http://127.0.0.1:{port}/readyz", timeout=2).status == 200: break
        except OSError: time.sleep(0.2)
    here = os.path.dirname(os.path.abspath(__file__))
    warm = subprocess.run([sys.executable, f"{here}/load.py", f"127.0.0.1:{port}", "m", *shlex.split(load_args)], capture_output=True, text=True)
    before = get("/metrics")["batch_shapes"]["by_phase"]
    t0 = time.perf_counter()
    run = subprocess.run([sys.executable, f"{here}/load.py", f"127.0.0.1:{port}", "m", *shlex.split(load_args)], capture_output=True, text=True)
    wall = time.perf_counter() - t0
    after = get("/metrics")["batch_shapes"]["by_phase"]
    summary = json.loads(run.stdout.strip().splitlines()[-1])
    for phase in ("decode_only", "mixed", "prefill_only"):
        it = after[phase]["iterations"] - before[phase]["iterations"]
        gpu = after[phase]["gpu_execution_ns"] - before[phase]["gpu_execution_ns"]
        if it:
            print(f"{phase}: iterations={it} gpu_ms_per_iter={gpu/it/1e6:.3f}")
    total_it = sum(after[k]["iterations"] - before[k]["iterations"] for k in after)
    total_gpu = sum(after[k]["gpu_execution_ns"] - before[k]["gpu_execution_ns"] for k in after)
    print(f"all: iterations={total_it} wall_ms_per_iter(approx, incl. load ramp)={wall*1e3/total_it:.3f} gpu_ms_per_iter={total_gpu/total_it/1e6:.3f} gpu_busy={total_gpu/1e9/wall:.1%}")
    print(f"load: tpot_p50={summary['tpot_p50_ms']} tok/s={summary['output_tok_s']}")
finally:
    os.killpg(p.pid, signal.SIGTERM); p.wait(timeout=60)
