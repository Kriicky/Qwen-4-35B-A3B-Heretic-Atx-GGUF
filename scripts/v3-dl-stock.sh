#!/bin/bash
cd /work/stock-ref
declare -A H=( [00020]=5fe2bf09c2b79565ba1e7ca0b9073696b2c7f640c4fbae14ea764b7e1cfaee29 [00028]=bc0b4441e9367b0bac72c40d5dc34ae289237c9bb9890f1c7d5e74f87f655990 [00031]=666d902ca53b8fe0be9053cb79a30337ded64a500432c16094e75c77c9e0f0b3 [00032]=38bdaf8a27f15e6d82ae29932db913535edf8cff958e08f18d55a12726930a24 [00033]=2d1211f241b8887c6b9cd19a67b52e0ddb8d5d23dc33d9fbb9e6dd9e09c1de6e )
date
for n in 00020 00028 00031 00032 00033; do
  f=model-$n-of-00033.safetensors
  for t in 1 2 3; do curl -fL -C - --retry 5 -o $f https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/c93e56b8/$f && break; done
  s=$(sha256sum $f | cut -d' ' -f1)
  [ "$s" = "${H[$n]}" ] && echo "OK $f $s" || echo "BAD $f $s"
done
date; echo DLDONE
