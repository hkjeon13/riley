source /data/psyche/riley-latency-20261207/env.sh
cd $W && rm -rf evidence/ab7-burst
BURST="--batch-token-budget 1024 --prefill-chunk-tokens 1024 --batch-shape-buckets 1,2,4,8,16,24,32,48,64,80,96,112,128,144,160,176,192,208,224,240,256,512,1024 --prefill-burst-steady-budget 256 --prefill-burst-max-decode-rows 32 --prefill-burst-min-prompt-tokens 512"
IDLE="--batch-token-budget 1024 --prefill-chunk-tokens 1024 --batch-shape-buckets 1,2,4,8,16,24,32,48,64,80,96,112,128,144,160,176,192,208,224,240,256,512,1024 --prefill-burst-steady-budget 256 --prefill-burst-max-decode-rows 0 --prefill-burst-min-prompt-tokens 512"
python3 riley_ab.py evidence/ab7-burst $M05 --binary steps256=$W/bin/riley-cand4 --binary burst=$W/bin/riley-cand4 --binary idle=$W/bin/riley-cand4 \
  --label-args "burst=$BURST" --label-args "idle=$IDLE" \
  --order steps256,burst,idle,idle,burst,steps256 --server-args "$LONG_ARGS" \
  --cell "rag-c1=--prompt-words 1500,3000 --max-tokens 128 --concurrency 1 --requests 16 --warmup 4" \
  --cell "rag6k-c1=--prompt-words 3000,5000 --max-tokens 128 --concurrency 1 --requests 16 --warmup 4" \
  --cell "rag-c8=--prompt-words 1500,3000 --max-tokens 128 --concurrency 8 --requests 64 --warmup 8" \
  --cell "rag-r3=--prompt-words 1500,3000 --max-tokens 128 --rate 3 --requests 64 --warmup 8" \
  --cell "closed-c8=--prompt-words 30 --max-tokens 64 --concurrency 8 --requests 192" > evidence/ab7-burst.log 2>&1
python3 riley_ab_digests.py evidence/ab7-burst > evidence/ab7-burst.summary 2>&1
touch evidence/ab7-burst.finished
