source /data/psyche/riley-latency-20261207/env.sh
cd $W && rm -rf evidence/ab3-long
python3 riley_ab.py evidence/ab3-long $M05 --binary base=$W/bin/riley-base --binary cand3=$W/bin/riley-cand3 \
  --order base,cand3,cand3,base --server-args "$LONG_ARGS" \
  --cell "rag-c1=--prompt-words 1500,3000 --max-tokens 128 --concurrency 1 --requests 16 --warmup 4" \
  --cell "rag-c8=--prompt-words 1500,3000 --max-tokens 128 --concurrency 8 --requests 64 --warmup 8" \
  --cell "rag-r3=--prompt-words 1500,3000 --max-tokens 128 --rate 3 --requests 64 --warmup 8" \
  --cell "rag-c32=--prompt-words 1500,3000 --max-tokens 128 --concurrency 32 --requests 96 --warmup 32" \
  --cell "reason-c8=--prompt-words 30 --max-tokens 1024 --concurrency 8 --requests 32 --warmup 8" > evidence/ab3-long.log 2>&1
python3 riley_ab_digests.py evidence/ab3-long > evidence/ab3-long.summary 2>&1
touch evidence/ab3-long.finished
