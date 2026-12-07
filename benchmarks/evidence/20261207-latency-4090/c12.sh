source /data/psyche/riley-latency-20261207/env.sh
cd $W
mkdir -p src-cand12 && tar xzf cand12.tgz -C src-cand12 2>/dev/null
./build.sh $W/src-cand12 cand12 || { echo build-failed > evidence/c12.status; touch evidence/c12.finished; exit 1; }
MID="--batch-token-budget 1024 --prefill-chunk-tokens 1024 --batch-shape-buckets 1,2,4,8,16,24,32,48,64,80,96,112,128,144,160,176,192,208,224,240,256,512,1024 --prefill-burst-steady-budget 512 --prefill-burst-max-decode-rows 0 --prefill-burst-min-prompt-tokens 512 --prefill-order shortest-first-v1"
rm -rf evidence/ab17-defaults
python3 riley_ab.py evidence/ab17-defaults $M05 --binary explicit=$W/bin/riley-cand11 --binary default=$W/bin/riley-cand12 \
  --label-args "explicit=$MID" \
  --order explicit,default,default,explicit --server-args "$LONG_ARGS" \
  --cell "rag-c1=--prompt-words 1500,3000 --max-tokens 128 --concurrency 1 --requests 16 --warmup 4" \
  --cell "rag-c8=--prompt-words 1500,3000 --max-tokens 128 --concurrency 8 --requests 64 --warmup 8" \
  --cell "closed-c8=--prompt-words 30 --max-tokens 64 --concurrency 8 --requests 192" > evidence/ab17-defaults.log 2>&1
python3 riley_ab_digests.py evidence/ab17-defaults > evidence/ab17-defaults.summary 2>&1
grep -h "batch-token-budget\|prefill-order" evidence/ab17-defaults/default-r1.server.log | head -3 >> evidence/c12.status
echo done >> evidence/c12.status; touch evidence/c12.finished
