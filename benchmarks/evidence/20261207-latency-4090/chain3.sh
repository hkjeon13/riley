source /data/psyche/riley-latency-20261207/env.sh
cd $W
until [ -e evidence/gs.finished ]; do sleep 10; done
printf '#!/bin/bash\nRILEY_GPU_SAMPLING=1 exec %s "$@"\n' "$W/bin/riley-cand4" > bin/riley-cand4gs && chmod +x bin/riley-cand4gs
rm -rf evidence/ab5-short
python3 riley_ab.py evidence/ab5-short $M05 --binary cand3=$W/bin/riley-cand3 --binary gs=$W/bin/riley-cand4gs \
  --order cand3,gs,gs,cand3 --server-args "$SHORT_ARGS" \
  --cell "greedy-c8=--prompt-words 30 --max-tokens 64 --concurrency 8 --requests 192" \
  --cell "sampled-c1=--prompt-words 30 --max-tokens 64 --concurrency 1 --requests 64 --warmup 8 $SAMP" \
  --cell "sampled-c8=--prompt-words 30 --max-tokens 64 --concurrency 8 --requests 192 $SAMP" \
  --cell "sampled-c32=--prompt-words 30 --max-tokens 64 --concurrency 32 --requests 192 $SAMP" > evidence/ab5-short.log 2>&1
python3 riley_ab_digests.py evidence/ab5-short > evidence/ab5-short.summary 2>&1
touch evidence/ab5-short.finished
# vLLM comparison on the 4090 (Phase 0.5): cand3 (default sampler) vs vLLM 0.27.1
python3 compare.py $W vs1-cand3 Qwen2.5-0.5B-Instruct-7ae557604adf67be50417f59c2c2f167def9a775 0 cand3 \
  --models-dir /data/psyche/riley-models --vllm-executable $W/vllm-venv/bin/vllm --load-script $W/load.py \
  --cuda-lib-dir /usr/local/cuda/lib64 --vllm-memory 0.6 --order rvvr \
  --scenarios closed-c1,closed-c8,closed-c32,sampled-c1,sampled-c8,sampled-c32,rag-c1,rag-c8,reason-c8 > evidence/vs1.log 2>&1
echo $? > evidence/vs1.status
