#!/usr/bin/env bash
# Perplexity of text models on English (WikiText-2) and Chinese (RDK documentation) text. Runs on the x86 server.
#   usage: perplexity.sh model.gguf [model.gguf ...]
#   W        work directory prepared by conversion/setup_server.sh (default ~/qwen35-x5)
#   THREADS  CPU threads (default 48)
set -euo pipefail
W=${W:-$HOME/qwen35-x5}; B=$W/build/host/bin/llama-perplexity; DATA=$W/data/ppl
[ $# -gt 0 ] || { sed -n 2,5p "$0" >&2; exit 2; }
[ -x "$B" ] || { echo "ERROR: $B missing; run conversion/build_llama.sh host first" >&2; exit 1; }
mkdir -p "$DATA"
if [ ! -f "$DATA/wiki.txt" ]; then # the first 400,000 bytes of the WikiText-2 raw test split
  curl -fsSL -o "$DATA/w.zip" https://huggingface.co/datasets/ggml-org/ci/resolve/main/wikitext-2-raw-v1.zip
  python3 -I -c "import sys, zipfile; z = zipfile.ZipFile(sys.argv[1]); n = [x for x in z.namelist() if x.endswith('wiki.test.raw')][0]; open(sys.argv[2], 'wb').write(z.read(n)[:400000])" "$DATA/w.zip" "$DATA/wiki.txt"
fi
if [ ! -f "$DATA/zh.txt" ]; then # three pages of the RDK documentation (the files change over time; keep zh.txt to compare runs)
  for f in 08_FAQ/01_hardware_and_system.md 02_System_configuration/04_frequency_management.md 07_Advanced_development/04_toolchain_development/expert/user_guide.md; do
    curl -fsSL "https://raw.githubusercontent.com/D-Robotics/rdk_doc/HEAD/docs/$f"; done > "$DATA/zh.txt"
fi
status=0
for m in "$@"; do
  for t in wiki zh; do
    log="$DATA/$(basename "$m" .gguf).$t.log"
    if "$B" -m "$m" -f "$DATA/$t.txt" -c 1024 --chunks 40 -t "${THREADS:-48}" -ngl 0 >"$log" 2>&1 &&
       r=$(grep -oE 'Final estimate: PPL = [0-9]+([.][0-9]+)? \+/- [0-9]+([.][0-9]+)?[[:space:]]*$' "$log" | tail -n 1); then
      echo "$(basename "$m") $t $r"
    else
      echo "ERROR: $m $t evaluation failed or produced no valid estimate. See $log" >&2
      status=1
    fi
  done
done
exit "$status"
