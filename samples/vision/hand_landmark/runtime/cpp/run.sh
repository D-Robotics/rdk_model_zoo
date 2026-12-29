#!/usr/bin/env bash
set -eu
exec "${HAND_LANDMARK_BIN:-$(dirname "$0")/build/hand_landmark}" "$@"
