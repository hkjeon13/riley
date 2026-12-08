#!/usr/bin/env bash
set -euo pipefail
cd -- "${1:-$(cd -- "$(dirname -- "$0")/.." && pwd)}"
contract=ci/serving-source-contract.json
jq -e '
    keys == ["distribution","reviewed_base_revision","schema_version","sources"] and
    .schema_version == "riley.serving-source-contract.v1" and
    .distribution == "docker-cu124-sm80-sm86-sm89" and
    (.reviewed_base_revision | test("^[0-9a-f]{40}$")) and
    (.sources | keys == [
      "crates/riley-server/src/inference_profile.rs", "crates/riley-server/src/main.rs",
      "deploy/docker/Dockerfile", "deploy/docker/Dockerfile.dockerignore", "deploy/docker/entrypoint.sh"
    ]) and all(.sources[]; test("^[0-9a-f]{64}$"))
' "$contract" >/dev/null
for file in $(jq -r '.sources | keys[]' "$contract"); do
    test -f "$file" && test ! -L "$file"
    read -r actual _ < <(sha256sum "$file")
    expected=$(jq -r --arg file "$file" '.sources[$file]' "$contract")
    if [[ "$expected" != "$actual" ]]; then
        echo "Reviewed source digest changed: $file" >&2
        exit 1
    fi
done
