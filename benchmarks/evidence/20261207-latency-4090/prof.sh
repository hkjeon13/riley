source /data/psyche/riley-latency-20261207/env.sh
cd $W
until [ -e evidence/ab8.finished -o -e evidence/ab8.failed ]; do sleep 15; done
mkdir -p evidence/prof
for c in 1 8; do
  /usr/local/cuda/bin/nsys profile -o evidence/prof/decode-c$c --force-overwrite true --trace cuda --cuda-graph-trace node \
    $W/bin/riley-cand4 serve --model $M05 --model-id m --bind 127.0.0.1:18440 $SHORT_ARGS --shutdown-on-stdin < <(sleep 100; echo stop) > evidence/prof/server-c$c.log 2>&1 &
  NP=$!
  for i in $(seq 1 120); do curl -sf http://127.0.0.1:18440/readyz >/dev/null && break; sleep 1; done
  python3 load.py 127.0.0.1:18440 m --prompt-words 30 --max-tokens 64 --concurrency $c --requests $((c*16)) --warmup 4 > evidence/prof/load-c$c.json
  wait $NP
  /usr/local/cuda/bin/nsys stats --report cuda_gpu_kern_sum --format csv -o evidence/prof/kern-c$c evidence/prof/decode-c$c.nsys-rep > /dev/null 2>&1
done
touch evidence/prof.finished
