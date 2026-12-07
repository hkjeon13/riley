source /data/psyche/riley-latency-20261207/env.sh
cd $W && rm -rf evidence/ab4-short
python3 riley_ab.py evidence/ab4-short $M05 --binary base=$W/bin/riley-base --binary cand3=$W/bin/riley-cand3 \
  --order base,cand3,cand3,base --server-args "$SHORT_ARGS" \
  --cell "greedy-c8=--prompt-words 30 --max-tokens 64 --concurrency 8 --requests 192" \
  --cell "sampled-c1=--prompt-words 30 --max-tokens 64 --concurrency 1 --requests 64 --warmup 8 $SAMP" \
  --cell "sampled-c8=--prompt-words 30 --max-tokens 64 --concurrency 8 --requests 192 $SAMP" \
  --cell "sampled-c32=--prompt-words 30 --max-tokens 64 --concurrency 32 --requests 192 $SAMP" > evidence/ab4-short.log 2>&1
python3 riley_ab_digests.py evidence/ab4-short > evidence/ab4-short.summary 2>&1
touch evidence/ab4-short.finished
