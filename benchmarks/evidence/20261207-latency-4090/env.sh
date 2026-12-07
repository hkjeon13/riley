W=/data/psyche/riley-latency-20261207
export LD_LIBRARY_PATH=/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}
export CUDA_VISIBLE_DEVICES=0
M05=/data/psyche/riley-models/Qwen2.5-0.5B-Instruct-7ae557604adf67be50417f59c2c2f167def9a775
SHORT_ARGS="--inference-profile native-bf16-varlen-v1 --max-active-sequences 32 --max-output-tokens 128 --max-weight-bytes 68719476736"
LONG_ARGS="--inference-profile native-bf16-varlen-v1 --max-active-sequences 32 --max-sequence-tokens 8192 --max-output-tokens 2048 --max-weight-bytes 68719476736"
SAMP="--request-seeds --extra '{\"temperature\":0.7,\"top_p\":0.9}'"
SAMPK="--request-seeds --extra '{\"temperature\":0.7,\"top_k\":50}'"
summ() { python3 - "$@" <<'PY'
import json,sys,glob,os
for f in sorted(glob.glob(sys.argv[1]+"/*-r*-*.json")):
    if f.endswith(".records.json"): continue
    d=json.load(open(f)); n=os.path.basename(f)[:-5]
    print(f"{n:28s} tok/s={d['output_tok_s']:7.0f} ttft50={d['ttft_p50_ms']:7.1f} ttft95={d['ttft_p95_ms']:7.1f} tpot50={d['tpot_p50_ms']:6.2f} itl99={d['itl_p99_ms']:6.1f}")
PY
}
