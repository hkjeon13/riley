#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
files=$(git ls-files -- '*.py' '*.pyi' '*.pyw' '*.pyx' '*.pxd' '*.pyc' '*.ipynb' '*.whl' ':(glob)**/pyproject.toml' ':(glob)**/uv.lock')
if [[ -n $files ]]; then
    printf 'Tracked Python sources or packages:\n%s\n' "$files" >&2
    exit 1
fi
