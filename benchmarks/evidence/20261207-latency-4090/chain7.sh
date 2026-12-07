source /data/psyche/riley-latency-20261207/env.sh
cd $W
until [ -e evidence/vs1b.status ]; do sleep 15; done
rm -rf evidence/ab6-meta
python3 riley_ab.py evidence/ab6-meta $M05 --binary sync=$W/bin/riley-cand4 --binary async=$W/bin/riley-cand4 \
  --label-args "async=--metadata-transport packed-async" \
  --order sync,async,async,sync --server-args "$SHORT_ARGS" \
  --cell "greedy-c1=--prompt-words 30 --max-tokens 64 --concurrency 1 --requests 64 --warmup 8" \
  --cell "greedy-c8=--prompt-words 30 --max-tokens 64 --concurrency 8 --requests 192" \
  --cell "greedy-c32=--prompt-words 30 --max-tokens 64 --concurrency 32 --requests 192" > evidence/ab6-meta.log 2>&1
python3 riley_ab_digests.py evidence/ab6-meta > evidence/ab6-meta.summary 2>&1
touch evidence/ab6-meta.finished
