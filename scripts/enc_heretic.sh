#!/bin/bash
# Container wrapper for atx_edit (the encoder binary is not part of this repo).
# usage: enc_heretic.sh <cpu|cuda> <out.gguf> [atx_edit args...]
#   TEMPLATE=<atx template gguf>  (default jakeatx 4.6bpw)
#   VALUES=<bf16 gguf>            (default heretic-bf16.gguf)
# Output is kept as <out>.partial by --resume; rename when all passes are done.
set -euo pipefail
mode=$1; out=$2; shift 2
WORK=${WORK:-/work}; TOOLS=${TOOLS:-/opt/atx_edit}; IMAGE=${IMAGE:-abl-tools:12.8.1}
TEMPLATE=${TEMPLATE:-/work/Qwen4-35B-A3B-ATX-24GB-4.6bpw.gguf}
VALUES=${VALUES:-/work/heretic-v3-bf16-44.gguf}
if [ "$mode" = cuda ]; then GPU="--gpus all"; BIN=/tools/atx_edit; EXTRA=--cuda; else GPU=""; BIN=/tools/atx_edit-cpu; EXTRA=""; fi
exec docker run --rm --name ai-enc-$$ $GPU -e LD_LIBRARY_PATH=/tools/lib \
  -v "$WORK":/work -v "$TOOLS":/tools:ro \
  "$IMAGE" "$BIN" --in "$TEMPLATE" --values-from "$VALUES" --out "$out" --resume $EXTRA "$@"
