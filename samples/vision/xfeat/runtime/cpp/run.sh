#!/usr/bin/env bash
set -eu
exec "${XFEAT_BIN:-$(dirname "$0")/build/xfeat}" "$@"
