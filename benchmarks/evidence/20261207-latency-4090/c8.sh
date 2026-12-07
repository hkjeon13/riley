source /data/psyche/riley-latency-20261207/env.sh
cd $W
mkdir -p src-cand8 && tar xzf cand8.tgz -C src-cand8 2>/dev/null
./build.sh $W/src-cand8 cand8 || { echo build-failed > evidence/c8.status; touch evidence/c8.finished; exit 1; }
export PATH=$W/tools-venv/bin:/usr/local/cuda/bin:$HOME/.cargo/bin:$PATH CUDA_HOME=/usr/local/cuda
cd src-cand8
: > $W/evidence/c8-gputest.log
for t in tensor_core_producer_gpu fused_decode_attention_gpu segment_decode_attention_gpu prompt_direct_attention_gpu flashinfer_attention_gpu; do
  cargo test --release -p riley-cuda --features cuda --test $t -- --ignored --test-threads 1 >> $W/evidence/c8-gputest.log 2>&1; echo "$t=$?" >> $W/evidence/c8.status
done
cd $W
rm -rf evidence/ab11-page
python3 riley_ab.py evidence/ab11-page $M05 --binary before=$W/bin/riley-cand7 --binary after=$W/bin/riley-cand8 \
  --order before,after,after,before --server-args "--inference-profile native-bf16-prefix-32k-v1 --max-weight-bytes 68719476736" \
  --cell "short-c1=--prompt-words 30 --max-tokens 64 --concurrency 1 --requests 32 --warmup 4" \
  --cell "short-c8=--prompt-words 30 --max-tokens 64 --concurrency 8 --requests 96 --warmup 8" \
  --cell "long7k=--prompt-words 6000 --max-tokens 64 --concurrency 1 --requests 4 --warmup 1" \
  --cell "long14k-c4=--prompt-words 12000 --max-tokens 64 --concurrency 4 --requests 8 --warmup 2" > evidence/ab11-page.log 2>&1
python3 riley_ab_digests.py evidence/ab11-page > evidence/ab11-page.summary 2>&1
touch evidence/c8.finished
