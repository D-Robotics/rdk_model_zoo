#!/usr/bin/env bash
set -eu
exec "$(dirname "$0")/build/hand_landmark" "$@"
