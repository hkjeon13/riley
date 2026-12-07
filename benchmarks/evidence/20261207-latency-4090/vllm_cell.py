#!/usr/bin/env python3
"""Start vLLM with given args, run load.py cells (NAME=args) twice, stop.
usage: vllm_cell.py OUT_DIR VLLM_BIN MODEL PORT 'vllm args' CELL..."""
import os, shlex, signal, subprocess, sys, time, urllib.request
out, vllm, model, port, vargs, *cells = sys.argv[1:]
os.makedirs(out, exist_ok=False)
here = os.path.dirname(os.path.abspath(__file__))
for rep in (1, 2):
    cmd = [vllm, "serve", model, "--served-model-name", "m", "--port", port, "--host", "127.0.0.1",
           "--generation-config", "vllm", "--disable-log-stats", "--no-enable-prefix-caching"] + shlex.split(vargs)
    log = open(f"{out}/v{rep}.server.log", "wb")
    env = dict(os.environ, PATH=os.path.dirname(vllm) + os.pathsep + os.environ.get("PATH", ""))
    env.pop("LD_LIBRARY_PATH", None)
    p = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True, env=env)
    try:
        deadline = time.time() + 1500
        while time.time() < deadline:
            if p.poll() is not None: sys.exit(f"vllm exited {p.returncode}")
            try:
                if urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2).status == 200: break
            except OSError: time.sleep(1)
        for cell in cells:
            name, args = cell.split("=", 1)
            r = subprocess.run([sys.executable, f"{here}/load.py", f"127.0.0.1:{port}", "m", *shlex.split(args),
                                "--out", f"{out}/v{rep}-{name}.json", "--records", f"{out}/v{rep}-{name}.records.json"],
                               capture_output=True, text=True)
            print(f"v{rep} {name}: {r.stdout.strip()[:300]} {r.stderr[-300:]}", flush=True)
    finally:
        try: os.killpg(p.pid, signal.SIGTERM)
        except ProcessLookupError: pass
        try: p.wait(timeout=120)
        except subprocess.TimeoutExpired: os.killpg(p.pid, signal.SIGKILL); p.wait()
    time.sleep(5)
