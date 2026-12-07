source /data/psyche/riley-latency-20261207/env.sh
cd $W
until [ -e evidence/prof.finished ]; do sleep 15; done
B="--batch-token-budget 1024 --prefill-chunk-tokens 1024 --batch-shape-buckets 1,2,4,8,16,24,32,48,64,80,96,112,128,144,160,176,192,208,224,240,256,384,512,1024 --prefill-burst-min-prompt-tokens 512"
rm -rf evidence/ab9-mid
python3 riley_ab.py evidence/ab9-mid $M05 --binary burst=$W/bin/riley-cand4 --binary mid512=$W/bin/riley-cand4 --binary mid384=$W/bin/riley-cand4 \
  --label-args "burst=$B --prefill-burst-steady-budget 256 --prefill-burst-max-decode-rows 32" \
  --label-args "mid512=$B --prefill-burst-steady-budget 512 --prefill-burst-max-decode-rows 0" \
  --label-args "mid384=$B --prefill-burst-steady-budget 384 --prefill-burst-max-decode-rows 0" \
  --order burst,mid512,mid384,mid384,mid512,burst --server-args "$LONG_ARGS" \
  --cell "rag-c1=--prompt-words 1500,3000 --max-tokens 128 --concurrency 1 --requests 16 --warmup 4" \
  --cell "rag-c8=--prompt-words 1500,3000 --max-tokens 128 --concurrency 8 --requests 64 --warmup 8" \
  --cell "rag-r3=--prompt-words 1500,3000 --max-tokens 128 --rate 3 --requests 64 --warmup 8" \
  --cell "closed-c8=--prompt-words 30 --max-tokens 64 --concurrency 8 --requests 192" > evidence/ab9-mid.log 2>&1
python3 riley_ab_digests.py evidence/ab9-mid > evidence/ab9-mid.summary 2>&1
touch evidence/ab9-mid.finished
