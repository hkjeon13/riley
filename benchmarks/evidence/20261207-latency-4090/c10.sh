source /data/psyche/riley-latency-20261207/env.sh
cd $W
cp src-cand10-load.py load.py 2>/dev/null
true
./build.sh $W/src-cand10 cand10 || { echo build-failed > evidence/c10.status; touch evidence/c10.finished; exit 1; }
MID="--batch-token-budget 1024 --prefill-chunk-tokens 1024 --batch-shape-buckets 1,2,4,8,16,24,32,48,64,80,96,112,128,144,160,176,192,208,224,240,256,512,1024 --prefill-burst-steady-budget 512 --prefill-burst-max-decode-rows 0 --prefill-burst-min-prompt-tokens 512"
rm -rf evidence/ab13-order evidence/ab14-lookahead evidence/ab15-span
python3 riley_ab.py evidence/ab13-order $M05 --binary arrival=$W/bin/riley-cand10 --binary shortest=$W/bin/riley-cand10 \
  --label-args "shortest=--prefill-order shortest-first-v1" \
  --order arrival,shortest,shortest,arrival --server-args "$LONG_ARGS $MID" \
  --cell "mixed-c8=--prompt-words 30,300,3000 --max-tokens 64 --concurrency 8 --requests 96 --warmup 8" \
  --cell "mixed-r6=--prompt-words 30,300,3000 --max-tokens 64 --rate 6 --requests 96 --warmup 8" \
  --cell "rag-c8=--prompt-words 1500,3000 --max-tokens 128 --concurrency 8 --requests 64 --warmup 8" \
  --cell "closed-c8=--prompt-words 30 --max-tokens 64 --concurrency 8 --requests 192" > evidence/ab13-order.log 2>&1
python3 riley_ab_digests.py evidence/ab13-order > evidence/ab13-order.summary 2>&1
python3 riley_ab.py evidence/ab14-lookahead $M05 --binary strict=$W/bin/riley-cand10 --binary look=$W/bin/riley-cand10 \
  --label-args "look=--admission-lookahead 4" \
  --order strict,look,look,strict --server-args "$LONG_ARGS --kv-blocks 600" \
  --cell "rag-c8=--prompt-words 1500,3000 --max-tokens 128 --concurrency 8 --requests 64 --warmup 8" \
  --cell "mixed-c8=--prompt-words 30,3000 --max-tokens 256 --concurrency 8 --requests 64 --warmup 8" > evidence/ab14-lookahead.log 2>&1
python3 riley_ab_digests.py evidence/ab14-lookahead > evidence/ab14-lookahead.summary 2>&1
python3 riley_ab.py evidence/ab15-span $M05 --binary cand8=$W/bin/riley-cand8 --binary cand10=$W/bin/riley-cand10 \
  --order cand8,cand10,cand10,cand8 --server-args "$SHORT_ARGS" \
  --cell "sampled-c1=--prompt-words 30 --max-tokens 64 --concurrency 1 --requests 64 --warmup 8 $SAMP" \
  --cell "sampled-c8=--prompt-words 30 --max-tokens 64 --concurrency 8 --requests 192 $SAMP" \
  --cell "sampled-c32=--prompt-words 30 --max-tokens 64 --concurrency 32 --requests 192 $SAMP" \
  --cell "greedy-c8=--prompt-words 30 --max-tokens 64 --concurrency 8 --requests 192" > evidence/ab15-span.log 2>&1
python3 riley_ab_digests.py evidence/ab15-span > evidence/ab15-span.summary 2>&1
echo done > evidence/c10.status
touch evidence/c10.finished
