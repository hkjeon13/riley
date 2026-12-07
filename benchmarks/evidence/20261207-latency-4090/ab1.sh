source /data/psyche/riley-latency-20261207/env.sh
cd $W && rm -rf evidence/ab1-short
python3 riley_ab.py evidence/ab1-short $M05 --binary base=$W/bin/riley-base --binary cand=$W/bin/riley-cand \
  --order base,cand,cand,base --server-args "$SHORT_ARGS" \
  --cell "greedy-c8=--prompt-words 30 --max-tokens 64 --concurrency 8 --requests 192" \
  --cell "sampled-c1=--prompt-words 30 --max-tokens 64 --concurrency 1 --requests 64 --warmup 8 $SAMP" \
  --cell "sampled-c8=--prompt-words 30 --max-tokens 64 --concurrency 8 --requests 192 $SAMP" \
  --cell "sampled-c32=--prompt-words 30 --max-tokens 64 --concurrency 32 --requests 192 $SAMP" \
  --cell "sampledk-c8=--prompt-words 30 --max-tokens 64 --concurrency 8 --requests 192 $SAMPK" > evidence/ab1-short.log 2>&1
summ evidence/ab1-short
