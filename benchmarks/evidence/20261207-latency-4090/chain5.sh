source /data/psyche/riley-latency-20261207/env.sh
cd $W
until [ -e evidence/gputest.status ]; do sleep 15; done
python3 compare.py $W vs2-gs Qwen2.5-0.5B-Instruct-7ae557604adf67be50417f59c2c2f167def9a775 0 cand4gs \
  --models-dir /data/psyche/riley-models --vllm-executable $W/vllm-venv/bin/vllm --load-script $W/load.py \
  --cuda-lib-dir /usr/local/cuda/lib64 --vllm-memory 0.6 --order rvvr \
  --scenarios sampled-c1,sampled-c8,sampled-c32 > evidence/vs2.log 2>&1
echo $? > evidence/vs2.status
