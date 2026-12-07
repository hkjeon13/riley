source /data/psyche/riley-latency-20261207/env.sh
cd $W
until [ -e evidence/chain9.finished ]; do sleep 15; done
run() {
  python3 compare.py $W $1 Qwen2.5-0.5B-Instruct-7ae557604adf67be50417f59c2c2f167def9a775 0 $2 \
    --models-dir /data/psyche/riley-models --vllm-executable $W/vllm312/bin/vllm --load-script $W/load.py \
    --cuda-lib-dir /usr/local/cuda/lib64 --vllm-memory 0.6 --order rvvr --startup-timeout 1500 --scenarios $3 > evidence/$1.log 2>&1
  echo $? > evidence/$1.status
}
run vs1d-cand3 cand3 closed-c1,closed-c8,closed-c32,sampled-c1,sampled-c8,sampled-c32,rag-c1,rag-c8,reason-c8
[ "$(cat evidence/vs2c-gs.status)" = "0" ] || run vs2d-gs cand4gs sampled-c1,sampled-c8,sampled-c32,closed-c8
touch evidence/chain10.finished
