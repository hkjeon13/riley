source /data/psyche/riley-latency-20261207/env.sh
cd $W
mkdir -p src-cand11 && tar xzf cand11.tgz -C src-cand11 2>/dev/null
./build.sh $W/src-cand11 cand11 || { echo build-failed > evidence/c11.status; touch evidence/c11.finished; exit 1; }
MID="--batch-token-budget 1024 --prefill-chunk-tokens 1024 --batch-shape-buckets 1,2,4,8,16,24,32,48,64,80,96,112,128,144,160,176,192,208,224,240,256,512,1024 --prefill-burst-steady-budget 512 --prefill-burst-max-decode-rows 0 --prefill-burst-min-prompt-tokens 512"
rm -rf evidence/ab16-inflight
python3 riley_ab.py evidence/ab16-inflight $M05 --binary compute=$W/bin/riley-cand11 --binary wait=$W/bin/riley-cand11 \
  --label-args "wait=--prefix-cache-inflight wait-v1" \
  --order compute,wait,wait,compute,compute,wait --server-args "$LONG_ARGS $MID --prefix-cache-blocks 2048" \
  --cell "coldwave-c16=--shared-prefix-words 2000 --prompt-words 20 --max-tokens 32 --concurrency 16 --requests 32 --warmup 0" > evidence/ab16-inflight.log 2>&1
python3 riley_ab_digests.py evidence/ab16-inflight > evidence/ab16-inflight.summary 2>&1
echo done > evidence/c11.status; touch evidence/c11.finished
