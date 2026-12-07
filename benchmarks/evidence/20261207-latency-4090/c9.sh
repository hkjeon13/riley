source /data/psyche/riley-latency-20261207/env.sh
cd $W
until [ -e evidence/c8.finished ]; do sleep 15; done
for v in t64 t128; do
  rm -rf src-cand9$v && mkdir -p src-cand9$v && tar xzf cand9.tgz -C src-cand9$v 2>/dev/null
done
sed -i 's/^#define RILEY_FI_CTA_TILE_Q 64$/#define RILEY_FI_CTA_TILE_Q 128/' src-cand9t128/kernels/src/fi_attention.cu
grep -n "define RILEY_FI_CTA_TILE_Q" src-cand9t128/kernels/src/fi_attention.cu > evidence/c9.status
./build.sh $W/src-cand9t64 cand9t64 && ./build.sh $W/src-cand9t128 cand9t128 || { echo build-failed >> evidence/c9.status; touch evidence/c9.finished; exit 1; }
M="--batch-token-budget 1024 --prefill-chunk-tokens 1024 --batch-shape-buckets 1,2,4,8,16,24,32,48,64,80,96,112,128,144,160,176,192,208,224,240,256,512,1024 --prefill-burst-steady-budget 512 --prefill-burst-max-decode-rows 0 --prefill-burst-min-prompt-tokens 512"
rm -rf evidence/ab12-tile
python3 riley_ab.py evidence/ab12-tile $M05 --binary t64=$W/bin/riley-cand9t64 --binary t128=$W/bin/riley-cand9t128 \
  --order t64,t128,t128,t64 --server-args "$LONG_ARGS $M" \
  --cell "rag-c1=--prompt-words 1500,3000 --max-tokens 128 --concurrency 1 --requests 16 --warmup 4" \
  --cell "rag6k-c1=--prompt-words 3000,5000 --max-tokens 128 --concurrency 1 --requests 16 --warmup 4" \
  --cell "rag-c8=--prompt-words 1500,3000 --max-tokens 128 --concurrency 8 --requests 64 --warmup 8" \
  --cell "reason-c8=--prompt-words 30 --max-tokens 1024 --concurrency 8 --requests 32 --warmup 8" \
  --cell "closed-c8=--prompt-words 30 --max-tokens 64 --concurrency 8 --requests 192" > evidence/ab12-tile.log 2>&1
python3 riley_ab_digests.py evidence/ab12-tile > evidence/ab12-tile.summary 2>&1
export PATH=$W/tools-venv/bin:/usr/local/cuda/bin:$HOME/.cargo/bin:$PATH CUDA_HOME=/usr/local/cuda
cd src-cand9t128 && cargo test --release -p riley-cuda --features cuda --test flashinfer_attention_gpu -- --ignored --test-threads 1 > $W/evidence/c9-gputest.log 2>&1; echo "t128-gputest=$?" >> $W/evidence/c9.status
touch $W/evidence/c9.finished
