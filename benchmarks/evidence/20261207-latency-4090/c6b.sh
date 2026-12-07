source /data/psyche/riley-latency-20261207/env.sh
cd $W
B="--batch-shape-buckets 1,2,4,8,16,24,32,48,64,80,96,112,128,144,160,176,192,208,224,240,256,512,1024,2048 --prefill-burst-min-prompt-tokens 512 --prefill-burst-max-decode-rows 0"
rm -rf evidence/ab10-2048
python3 riley_ab.py evidence/ab10-2048 $M05 --binary w1024=$W/bin/riley-cand6 --binary w2048=$W/bin/riley-cand6 \
  --label-args "w1024=--batch-token-budget 1024 --prefill-chunk-tokens 1024 --prefill-burst-steady-budget 512 $B" \
  --label-args "w2048=--batch-token-budget 2048 --prefill-chunk-tokens 2048 --prefill-burst-steady-budget 512 $B" \
  --order w1024,w2048,w2048,w1024 --server-args "$LONG_ARGS" \
  --cell "rag-c1=--prompt-words 1500,3000 --max-tokens 128 --concurrency 1 --requests 16 --warmup 4" \
  --cell "rag6k-c1=--prompt-words 3000,5000 --max-tokens 128 --concurrency 1 --requests 16 --warmup 4" \
  --cell "rag-c8=--prompt-words 1500,3000 --max-tokens 128 --concurrency 8 --requests 64 --warmup 8" \
  --cell "closed-c8=--prompt-words 30 --max-tokens 64 --concurrency 8 --requests 192" > evidence/ab10-2048.log 2>&1
python3 riley_ab_digests.py evidence/ab10-2048 > evidence/ab10-2048.summary 2>&1
touch evidence/c6.finished
