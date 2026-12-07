source /data/psyche/riley-latency-20261207/env.sh
cd $W
until [ -e evidence/vs2.status ]; do sleep 15; done
python3 compare.py $W vs1b-cand3 Qwen2.5-0.5B-Instruct-7ae557604adf67be50417f59c2c2f167def9a775 0 cand3 \
  --models-dir /data/psyche/riley-models --vllm-executable $W/vllm-venv/bin/vllm --load-script $W/load.py \
  --cuda-lib-dir /usr/local/cuda/lib64 --vllm-memory 0.6 --order rvvr \
  --scenarios closed-c1,closed-c8,closed-c32,sampled-c1,sampled-c8,sampled-c32,rag-c1,rag-c8,reason-c8 > evidence/vs1b.log 2>&1
echo $? > evidence/vs1b.status
