#!/usr/bin/env bash
set -eu
export RILEY_NATIVE_D128_DECODE_SEGMENT_MODE=1
exec "$RILEY_BASE_BINARY" "$@"
