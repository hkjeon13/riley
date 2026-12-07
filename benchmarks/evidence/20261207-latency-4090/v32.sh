source /data/psyche/riley-latency-20261207/env.sh
cd $W
until [ -e evidence/ab9-mid.finished ]; do sleep 15; done
rm -rf evidence/vllm-32k
python3 vllm_cell.py evidence/vllm-32k $W/vllm312/bin/vllm $M05 18310 "--max-model-len 32768 --gpu-memory-utilization 0.6 --max-num-seqs 8" \
  "long7k=--prompt-words 6000 --max-tokens 64 --concurrency 1 --requests 4 --warmup 1" \
  "long14k=--prompt-words 12000 --max-tokens 64 --concurrency 1 --requests 4 --warmup 1" \
  "long28k=--prompt-words 24000 --max-tokens 64 --concurrency 1 --requests 4 --warmup 1" \
  "long14k-c4=--prompt-words 12000 --max-tokens 64 --concurrency 4 --requests 8 --warmup 2" > evidence/vllm-32k.log 2>&1
touch evidence/v32.finished
