#!/usr/bin/env bash
set -euo pipefail
image=$1 revision=$2 source_root=$3 archive=$4 stub=$5 out=$6
[[ "$image" =~ ^sha256:[0-9a-f]{64}$ && "$revision" =~ ^[0-9a-f]{40}$ ]]
test -f "$stub" && test ! -L "$stub" && test "$(basename "$stub")" = libcuda.so.1
hash() { sha256sum "$1" | cut -d ' ' -f 1; }
archive_sha=$(hash "$archive")
docker image inspect "$image" > "$out/image-inspect.json"
jq -e --arg id "$image" --arg revision "$revision" --arg sha "$archive_sha" '
  length == 1 and (.[0] |
    .Id == $id and .Os == "linux" and .Architecture == "amd64" and
    (.Config | .User == "65532:65532" and
     .Entrypoint == ["/opt/riley/bin/riley-docker"] and .Cmd == ["help"] and
     (.Volumes | has("/models")) and (.ExposedPorts | has("8080/tcp")) and
     (.Env | index("RILEY_MODEL_DIR=/models") and index("RILEY_BIND=0.0.0.0:8080")) and
     .Labels["org.opencontainers.image.revision"] == $revision and
     .Labels["io.riley.source-archive-sha256"] == $sha))
' "$out/image-inspect.json" >/dev/null
base=(docker run --rm --network none -e NVIDIA_VISIBLE_DEVICES=void)
cmd=("${base[@]}" "$image")
shell=("${base[@]}" --entrypoint /bin/sh "$image" -ec)
stub_path=/run/riley-ci-driver/libcuda.so.1
stub_flags=(--mount "type=bind,src=$stub,dst=$stub_path,readonly" -e LD_LIBRARY_PATH=/run/riley-ci-driver)
cli=("${base[@]}" "${stub_flags[@]}" "$image")
cli_shell=("${base[@]}" "${stub_flags[@]}" --entrypoint /bin/sh "$image" -ec)
ldd='ldd /opt/riley/bin/riley; ldd /opt/riley/bin/riley-checkpoint'
"${shell[@]}" "$ldd" > "$out/runtime-dependencies.txt"
test "$(awk '/=> not found$/ {print $1}' "$out/runtime-dependencies.txt")" = libcuda.so.1
grep -q libcublas "$out/runtime-dependencies.txt"
grep -q libcudart "$out/runtime-dependencies.txt"
"${cli_shell[@]}" "$ldd" > "$out/cpu-cli-dependencies.txt"
if grep -q '=> not found' "$out/cpu-cli-dependencies.txt"; then
    echo "CPU CLI has an unresolved runtime dependency" >&2
    exit 1
fi
grep -Fq "libcuda.so.1 => $stub_path" "$out/cpu-cli-dependencies.txt"
"${cli[@]}" --version > "$out/version.txt"
grep -Eq '^riley [^ ]+ \(server=true, cuda=true, cuda_abi=[0-9]+\)$' "$out/version.txt"
"${cli[@]}" serve --help > "$out/serve-help.txt"
grep -Fq 'riley serve --model PATH' "$out/serve-help.txt"
grep -Fq -- --inference-profile "$out/serve-help.txt"
"${cmd[@]}" riley-checkpoint --help > "$out/checkpoint-help.txt"
grep -Fq -- --allow-network "$out/checkpoint-help.txt"
"${cmd[@]}" presets > "$out/presets.txt"
for preset in "$source_root"/deploy/docker/presets/*.json; do basename "$preset" .json; done |
    LC_ALL=C sort > "$out/presets-expected.txt"
awk '{print $1}' "$out/presets.txt" | LC_ALL=C sort | diff - "$out/presets-expected.txt"
"${shell[@]}" 'test "$(id -u):$(id -g)" = 65532:65532; find /opt/riley -type f -exec sha256sum {} +' > "$out/runtime.sha256"
check_file() { printf '%s  %s\n' "$(hash "$1")" "$2"; }
{
    check_file "$source_root/deploy/docker/entrypoint.sh" /opt/riley/bin/riley-docker
    check_file "$source_root/LICENSE" /opt/riley/licenses/LICENSE
    check_file "$source_root/third_party/flashinfer/LICENSE" /opt/riley/licenses/flashinfer/LICENSE
    for preset in "$source_root"/deploy/docker/presets/*.json; do
        check_file "$preset" "/opt/riley/presets/${preset##*/}"
    done
} | LC_ALL=C sort > "$out/runtime-expected.sha256"
for binary in /opt/riley/bin/riley /opt/riley/bin/riley-checkpoint; do
    test "$(awk -v binary="$binary" '$2 == binary {n++} END {print n+0}' "$out/runtime.sha256")" = 1
done
awk '$2 != "/opt/riley/bin/riley" && $2 != "/opt/riley/bin/riley-checkpoint"' "$out/runtime.sha256" |
    LC_ALL=C sort | diff - "$out/runtime-expected.sha256"
jq -n --arg image "$image" --arg revision "$revision" --arg archive "$archive_sha" \
    --arg version "$(cat "$out/version.txt")" --arg stub "$(hash "$stub")" \
    '{schema_version:"riley.distribution-image-check.v2",status:"passed",image_id:$image,
      source_revision:$revision,source_archive_sha256:$archive,version:$version,
      cpu_cli_driver_stub_sha256:$stub}' > "$out/report.json"
