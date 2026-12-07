source /data/psyche/riley-latency-20261207/env.sh
cd $W
until [ -e evidence/ab7-burst.finished ]; do sleep 15; done
mkdir -p src-cand5 && tar xzf cand5.tgz -C src-cand5 2>/dev/null
./build.sh $W/src-cand5 cand5 || { touch evidence/ab8.failed; exit 1; }
CELLS=(--cell "long7k=--prompt-words 6000 --max-tokens 64 --concurrency 1 --requests 4 --warmup 1"
       --cell "long14k=--prompt-words 12000 --max-tokens 64 --concurrency 1 --requests 4 --warmup 1"
       --cell "long28k=--prompt-words 24000 --max-tokens 64 --concurrency 1 --requests 4 --warmup 1"
       --cell "long14k-c4=--prompt-words 12000 --max-tokens 64 --concurrency 4 --requests 8 --warmup 2")
rm -rf evidence/ab8-32k
python3 riley_ab.py evidence/ab8-32k $M05 --binary page=$W/bin/riley-cand5 --binary tile=$W/bin/riley-cand5 \
  --label-args "page=--inference-profile native-bf16-prefix-32k-v1" --label-args "tile=--inference-profile native-bf16-prefix-32k-tile-v1" \
  --order page,tile,tile,page --server-args "--max-weight-bytes 68719476736" "${CELLS[@]}" > evidence/ab8-32k.log 2>&1
python3 riley_ab_digests.py evidence/ab8-32k > evidence/ab8-32k.summary 2>&1
python3 vllm_cell.py evidence/vllm-32k $W/vllm312/bin/vllm $M05 18310 "--max-model-len 32768 --gpu-memory-utilization 0.6 --max-num-seqs 8" \
  "long7k=--prompt-words 6000 --max-tokens 64 --concurrency 1 --requests 4 --warmup 1" \
  "long14k=--prompt-words 12000 --max-tokens 64 --concurrency 1 --requests 4 --warmup 1" \
  "long28k=--prompt-words 24000 --max-tokens 64 --concurrency 1 --requests 4 --warmup 1" \
  "long14k-c4=--prompt-words 12000 --max-tokens 64 --concurrency 4 --requests 8 --warmup 2" > evidence/vllm-32k.log 2>&1
touch evidence/ab8.finished
