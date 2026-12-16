#!/bin/bash
cd /work/v3-src
declare -A H=( [00020]=e9475ef335905ad77d7b22efd101736904c74246af3533b9c160cbb449390df7 [00028]=d7a64b459101e68d206effed270f8e53fa94b45218e9fba103fd65f0d55f13de [00031]=5b6b9c3c6dd716c0bf31c97aad288a1d8e9753ef112e2aee3425c8d9c9bbd528 [00032]=19e76b02a37cb0e05f1c7e4e6b9b7c760c0f9379d33bda4e8a38693db6c4f966 [00033]=8807eb5400b7b1054c5981b06e102ad4595a44dded8197a6a029cc2a63a533a4 )
date
for n in 00020 00028 00031 00032 00033; do
  f=model-$n-of-00033.safetensors
  for t in 1 2 3; do curl -fL -C - --retry 5 -o $f https://huggingface.co/OS-Software/Qwen4-35B-A3B-Uncensored-Heretic-v3/resolve/main/$f && break; done
  s=$(sha256sum $f | cut -d' ' -f1)
  [ "$s" = "${H[$n]}" ] && echo "OK $f $s" || echo "BAD $f $s"
done
date; echo DLDONE
