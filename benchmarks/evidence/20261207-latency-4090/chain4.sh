W=/data/psyche/riley-latency-20261207
cd $W
until [ -e evidence/vs1.status ]; do sleep 15; done
export PATH=$W/tools-venv/bin:/usr/local/cuda/bin:$HOME/.cargo/bin:$PATH CUDA_HOME=/usr/local/cuda LD_LIBRARY_PATH=/usr/local/cuda/lib64 CUDA_VISIBLE_DEVICES=0
cd src-cand4 && cargo test --release -p riley-cuda --features cuda --test bf16_sample_gpu -- --ignored > $W/evidence/gputest.log 2>&1
echo $? > $W/evidence/gputest.status
