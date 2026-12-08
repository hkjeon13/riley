#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
# Cargo validates the lock file, checksums and dependency resolution itself.
# Compare the exact allowed registry crate identities and checksums to its lock.
lock_entries() {
    awk -F'"' '
        /^name = / {name=$2}
        /^version = "/ {version=$2}
        /^source = / {source=$2}
        /^checksum = / { print name,version,source,$2; source="" }
        /^\[\[package\]\]/ { if (source!="") exit 1 }
        END { if (source!="") exit 1 }
    ' Cargo.lock
}
approved_entries() {
    awk -F'"' '
        /^\[\[packages\]\]/ {packages=1}
        packages && /^name = / {name=$2}
        packages && /^version = / {version=$2}
        packages && /^source = / {source=$2}
        packages && /^checksum = / {print name,version,source,$2}
    ' ci/approved_cargo_dependencies.toml
}
locked=$(lock_entries)
approved=$(approved_entries)
diff -u <(printf '%s\n' "$approved" | LC_ALL=C sort) <(printf '%s\n' "$locked" | LC_ALL=C sort)
cargo metadata --locked --format-version 1 --no-deps >/dev/null
