#!/usr/bin/env bash
# Run Qwen3.5-0.8B on the RDK X5: text on the CPU (llama.cpp), images on the BPU.
#   run.sh chat                      interactive chat
#   run.sh ask "question"            one answer, then exit
#   run.sh see photo.jpg "question"  ask about a picture
#   run.sh serve [port]              OpenAI-compatible server on 127.0.0.1 (HOST=0.0.0.0 to expose it)
#   run.sh web [port]               chat window in the browser (8080) and Ollama's API for apps (11434); HOST=0.0.0.0 opens both to your network
#   run.sh bench                     speed of the text model
# Environment: MODEL_DIR (../../model), BIN_DIR (./build/bin), MODEL, VIT (comma-separated BPU models), THREADS (8), CTX (4096),
#   THINK=1 to let the model reason first, CPU_VISION=1 to skip the BPU, HOST (127.0.0.1) for serve and web.
set -euo pipefail
D=$(cd "$(dirname "$(readlink -f "$0")")" && pwd)
B=${BIN_DIR:-$D/build/bin}
M=${MODEL_DIR:-$D/../../model}
MODEL=${MODEL:-$M/qwen3.5-0.8b-x5-s8.gguf}
MMPROJ=$M/mmproj-F16.gguf
# every compiled size; each picture uses the one with the closest aspect ratio
VIT=${VIT:-$(ls "$M"/qwen35_vit_x5_*x*.bin 2>/dev/null | paste -sd, - || true)}
COMMON=(-m "$MODEL" -t "${THREADS:-8}" -c "${CTX:-4096}")
THINKING=(--reasoning off); [ "${THINK:-0}" = 1 ] && THINKING=(--reasoning on)
if [ "${CPU_VISION:-0}" != 1 ] && [ -n "$VIT" ]; then export MTMD_BPU_VIT=$VIT; fi

cmd=${1:-help}; shift || true
case $cmd in
  help|-h|--help) sed -n 2,11p "$0"; exit 0 ;;
  chat|ask|see|serve|web|ollama|bench) ;;
  *) echo "unknown command: $cmd" >&2; sed -n 2,11p "$0" >&2; exit 1 ;;
esac
req_bin=llama-cli
case $cmd in
  see) req_bin=llama-mtmd-cli ;;
  serve|web|ollama) req_bin=llama-server ;;
  bench) req_bin=llama-bench ;;
esac
[ -x "$B/$req_bin" ] || { echo "programs not found in $B ($req_bin missing): run ./build.sh first" >&2; exit 1; }
[ -f "$MODEL" ] || { echo "model not found: $MODEL; run ../../model/download_model.sh first" >&2; exit 1; }
case $cmd in
  see|serve|web|ollama)
    [ -f "$MMPROJ" ] || { echo "vision projector not found: $MMPROJ; run ../../model/download_model.sh all first" >&2; exit 1; } ;;
esac
case $cmd in
  chat)  exec "$B/llama-cli" "${COMMON[@]}" "${THINKING[@]}" "$@" ;;
  ask)   [ $# -ge 1 ] || { echo "usage: $0 ask \"question\"" >&2; exit 2; }
         exec "$B/llama-cli" "${COMMON[@]}" "${THINKING[@]}" -st --no-display-prompt -n "${N:-512}" -p "$1" < /dev/null ;;
  see)   [ $# -ge 1 ] || { echo "usage: $0 see photo.jpg [\"question\"]" >&2; exit 2; }
         # a one-off question needs only the model that fits this picture; loading all of them takes 12 s more
         if [ -n "${MTMD_BPU_VIT:-}" ]; then MTMD_BPU_VIT=$(python3 - "$1" "$MTMD_BPU_VIT" 2>/dev/null <<'PY' || echo "$MTMD_BPU_VIT"
import math, re, sys
from PIL import Image
w, h = Image.open(sys.argv[1]).size
size = lambda f: [int(v) for v in re.search(r"(\d+)x(\d+)\.bin$", f).groups()]
print(min(sys.argv[2].split(","), key=lambda f: abs(math.log(size(f)[0] / size(f)[1]) - math.log(w / h))))
PY
); fi
         "$B/llama-mtmd-cli" "${COMMON[@]}" --mmproj "$MMPROJ" --no-warmup --jinja --chat-template "$(cat "$D/no_think.jinja")" --temp "${TEMP_:-0.2}" -n "${N:-256}" -lv 4 \
           --image "$1" -p "${2:-描述一下这张图片。}" < /dev/null \
           2> >(sed -unE 's/\x1b\[[0-9;]*m//g; s/.*(vision: [0-9]+x.*)/[\1]/p; s/.*(bpu: .*failed.*)/[\1]/p; /^error/p; s/.*  eval time = .*, *([0-9.]+) tokens per second.*/[text: \1 tokens per second]/p' >&2)
         sleep 0.3 ;;
  serve) # the built-in chat page would send about 1,200 tokens of tool descriptions with every chat, 19 s here and no use to a 0.8B model
         exec "$B/llama-server" --ui-config '{"customJson":"{\"tools\":[]}"}' "${COMMON[@]}" "${THINKING[@]}" --mmproj "$MMPROJ" --alias "${NAME:-Qwen3.5-0.8B}" --no-warmup -np 1 --host "${HOST:-127.0.0.1}" --port "${1:-8080}" ;;
  web|ollama)
         L=${LLM_PORT:-8080}; H=${HOST:-127.0.0.1}; W=${1:-11434}
         if [ "$(curl -s -m 2 "127.0.0.1:$W/")" = "Ollama is running" ]; then
           IP=127.0.0.1; [ "$H" = 127.0.0.1 ] || IP=$(hostname -I | awk '{print $1}')
           echo "already running"; curl -sf -m 2 "http://127.0.0.1:$L/health" >/dev/null && echo "chat window:      http://$IP:$L"; echo "for Ollama apps:  http://$IP:$W"; echo "to stop it:       pkill -f ollama_api.py"; exit 0; fi
         if (exec 3<>"/dev/tcp/127.0.0.1/$W") 2>/dev/null; then echo "port $W is used by another program; pick one, for example:  $0 web 11500" >&2; exit 1; fi
         if ! curl -sf "127.0.0.1:$L/health" >/dev/null; then
           echo "loading the model, about 20 s"; LOG=${LOG_DIR:-/tmp}/qwen35-serve.log; HOST=$H "$0" serve "$L" > "$LOG" 2>&1 & P=$!; trap 'kill $P 2>/dev/null' EXIT
           until curl -sf "127.0.0.1:$L/health" >/dev/null; do kill -0 $P 2>/dev/null || { tail -n 5 "$LOG"; exit 1; }; sleep 1; done
         fi
         IP=127.0.0.1; [ "$H" = 127.0.0.1 ] || IP=$(hostname -I | awk '{print $1}')
         curl -sf -m 2 "http://$IP:$L/health" >/dev/null && echo "chat window:      http://$IP:$L"
         echo "for Ollama apps:  http://$IP:$W   model qwen3.5:0.8b"
         [ "$H" = 127.0.0.1 ] || echo "(no password: anyone on this network can use them)"
         HOST=$H PORT=$W LLAMA=http://127.0.0.1:$L NAME=qwen3.5:0.8b python3 "$D/ollama_api.py" ;;
  bench) exec "$B/llama-bench" -m "$MODEL" -t 4,8 -p 128 -n 32 -r 3 ;;
esac
