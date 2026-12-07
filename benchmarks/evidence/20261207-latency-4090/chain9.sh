source /data/psyche/riley-latency-20261207/env.sh
cd $W
until [ -e evidence/vs2b.status ]; do sleep 15; done
tools-venv/bin/pip install -q uv > vllm312-install.log 2>&1
tools-venv/bin/uv venv -p 3.12 vllm312 >> vllm312-install.log 2>&1
VIRTUAL_ENV=$W/vllm312 tools-venv/bin/uv pip install --python vllm312/bin/python vllm==0.27.1 >> vllm312-install.log 2>&1
echo $? > vllm312-install.status
vllm312/bin/python -c "import vllm, torch, flashinfer; print(vllm.__version__, torch.__version__, flashinfer.__version__)" >> vllm312-install.status 2>&1
for spec in "vs1c-cand3 cand3 closed-c1,closed-c8,closed-c32,sampled-c1,sampled-c8,sampled-c32,rag-c1,rag-c8,reason-c8" "vs2c-gs cand4gs sampled-c1,sampled-c8,sampled-c32,closed-c8"; do
  set -- $spec
  python3 compare.py $W $1 Qwen2.5-0.5B-Instruct-7ae557604adf67be50417f59c2c2f167def9a775 0 $2 \
    --models-dir /data/psyche/riley-models --vllm-executable $W/vllm312/bin/vllm --load-script $W/load.py \
    --cuda-lib-dir /usr/local/cuda/lib64 --vllm-memory 0.6 --order rvvr --scenarios $3 > evidence/$1.log 2>&1
  echo $? > evidence/$1.status
done
touch evidence/chain9.finished
