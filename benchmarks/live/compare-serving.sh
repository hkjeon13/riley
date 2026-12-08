#!/usr/bin/env bash
set -euo pipefail

if [[ $# != 4 ]]; then
    echo "usage: $0 RILEY_BINARY BENCH_BINARY CHECKPOINT_DIR OUTPUT_DIR" >&2
    exit 2
fi
riley=$1
bench=$2
checkpoint=$(cd -- "$3" && pwd)
out=$4
gpu=${RILEY_GPU:-0}
riley_port=${RILEY_PORT:-18474}
vllm_port=${VLLM_PORT:-18475}
# Official v0.27.1-cu129 linux/amd64 image.
image=${VLLM_IMAGE:-vllm/vllm-openai@sha256:6666717cd1cadf9adfff8abec9c3f2eca6e27e742de06fe7d7f129fa3d647732}
concurrency=${CONCURRENCY:-4}
requests=${REQUESTS:-24}
words=${PROMPT_WORDS:-768}
tokens=${MAX_TOKENS:-64}
context=${CONTEXT:-4096}
container=
pid=
mkdir -- "$out"

cleanup() {
    if [[ -n $pid ]]; then
        kill -TERM "$pid" 2>/dev/null || true
        wait "$pid" 2>/dev/null || true
        pid=
    fi
    if [[ -n $container ]]; then
        docker rm -f "$container" >/dev/null
        container=
    fi
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

probe() {
    for ((attempt = 0; attempt < 600; attempt++)); do
        if curl --silent --fail --max-time 2 "$1$2" >/dev/null; then
            return
        fi
        if [[ -n $pid ]] && ! kill -0 "$pid" 2>/dev/null; then return 1; fi
        if [[ -n $container ]] && [[ $(docker inspect -f '{{.State.Running}}' "$container") != true ]]; then
            return 1
        fi
        sleep 2
    done
    return 1
}

docker image inspect "$image" > "$out/vllm-image.json"
sha256sum "$checkpoint/riley-checkpoint.json" > "$out/checkpoint.sha256"
sha256sum "$riley" "$bench" > "$out/binaries.sha256"
printf '%s\n' "$gpu" > "$out/gpu-index"
for run in riley-1 vllm-1 vllm-2 riley-2; do
    if [[ $run == riley-* ]]; then
        base="http://127.0.0.1:$riley_port"
        CUDA_VISIBLE_DEVICES="$gpu" "$riley" serve --model "$checkpoint" --model-id bench             --bind "127.0.0.1:$riley_port" --inference-profile native-bf16-varlen-v1             --max-active-sequences "$concurrency" --max-sequence-tokens "$context"             --max-output-tokens "$tokens" --max-weight-bytes "${MAX_WEIGHT_BYTES:-17179869184}"             > "$out/$run.log" 2>&1 &
        pid=$!
        probe "$base" /readyz
    else
        base="http://127.0.0.1:$vllm_port"
        container=$(docker run -d --pull never --gpus "device=$gpu" --shm-size 2g             --publish "127.0.0.1:$vllm_port:8000"             --mount "type=bind,src=$checkpoint,dst=/checkpoint,readonly"             -e HF_HUB_OFFLINE=1 -e VLLM_NO_USAGE_STATS=1             "$image" --model /checkpoint --served-model-name bench --dtype bfloat16             --max-model-len "$context" --max-num-seqs "$concurrency"             --generation-config vllm --no-enable-prefix-caching)
        if ! probe "$base" /health; then
            docker logs "$container" > "$out/$run.log" 2>&1
            exit 1
        fi
    fi
    status=0
    "$bench" "$base" bench "$concurrency" "$requests" "$words" "$tokens" > "$out/$run.json" || status=$?
    if [[ -n $container ]]; then docker logs "$container" > "$out/$run.log" 2>&1; fi
    cleanup
    if (( status != 0 )); then exit "$status"; fi
done
# Compare the same request IDs, prompts and input token counts across all four runs.
jq -e -s 'map(.records | map([.request, .prompt_sha256, .prompt_tokens])) | unique | length == 1' \
    "$out"/{riley-1,vllm-1,vllm-2,riley-2}.json >/dev/null
