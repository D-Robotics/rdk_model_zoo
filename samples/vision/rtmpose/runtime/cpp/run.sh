#!/usr/bin/env bash
set -eu
exec "${RTMPOSE_BIN:-$(dirname "$0")/build/rtmpose}" "$@"
