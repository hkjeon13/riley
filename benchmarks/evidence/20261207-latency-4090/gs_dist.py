#!/usr/bin/env python3
"""First-token distribution of N seeded requests on one prompt, per server.
usage: gs_dist.py OUT.json BINARY MODEL PORT 'server args' [ENV=VAL ...]"""
import collections, json, os, shlex, signal, subprocess, sys, time, urllib.request
out, binary, model, port, server_args, *envs = sys.argv[1:]
env = dict(os.environ, **dict(e.split("=", 1) for e in envs))
cmd = [binary, "serve", "--model", model, "--model-id", "m", "--bind", f"127.0.0.1:{port}"] + shlex.split(server_args)
p = subprocess.Popen(cmd, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
def post(body):
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read())
result = {}
try:
    for _ in range(1200):
        try:
            if urllib.request.urlopen(f"http://127.0.0.1:{port}/readyz", timeout=2).status == 200: break
        except OSError: time.sleep(0.25)
    for name, prompt, extra in [
        ("story", "Write the first word of a short story about a fox.", {"temperature": 1.0, "top_p": 1.0}),
        ("story-p09", "Write the first word of a short story about a fox.", {"temperature": 0.7, "top_p": 0.9}),
        ("color", "Name a color.", {"temperature": 1.3, "top_p": 0.95}),
    ]:
        counts = collections.Counter()
        texts = []
        for seed in range(600):
            body = {"model": "m", "messages": [{"role": "user", "content": prompt}], "max_tokens": 3,
                    "seed": seed, "return_token_ids": True, **extra}
            r = post(body)
            ids = r["choices"][0].get("token_ids") or []
            counts[ids[0] if ids else -1] += 1
            if seed < 5: texts.append(r["choices"][0]["message"]["content"])
        result[name] = {"counts": {str(k): v for k, v in counts.items()}, "samples": texts}
finally:
    os.killpg(p.pid, signal.SIGTERM); p.wait(timeout=120)
json.dump(result, open(out, "w"), indent=1)
print("written", out)
