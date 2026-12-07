source /data/psyche/riley-latency-20261207/env.sh
cd $W && rm -rf evidence/ab2-short
python3 riley_ab.py evidence/ab2-short $M05 --binary base=$W/bin/riley-base --binary cand2=$W/bin/riley-cand2 \
  --order base,cand2,cand2,base --server-args "$SHORT_ARGS" \
  --cell "greedy-c8=--prompt-words 30 --max-tokens 64 --concurrency 8 --requests 192" \
  --cell "sampled-c1=--prompt-words 30 --max-tokens 64 --concurrency 1 --requests 64 --warmup 8 $SAMP" \
  --cell "sampled-c8=--prompt-words 30 --max-tokens 64 --concurrency 8 --requests 192 $SAMP" \
  --cell "sampled-c32=--prompt-words 30 --max-tokens 64 --concurrency 32 --requests 192 $SAMP" > evidence/ab2-short.log 2>&1
python3 riley_ab_digests.py evidence/ab2-short > evidence/ab2-short.summary 2>&1
touch evidence/ab2-short.finished
