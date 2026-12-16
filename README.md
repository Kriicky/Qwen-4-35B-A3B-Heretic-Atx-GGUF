<!-- TODO: user supplies header gif. Put the file at assets/header.gif (this line and the image tag below can stay as they are). -->
![header](assets/header.gif)

# Qwen-4-35B-A3B Heretic v3 ATX 24GB 4.6bpw (llamAmpere, RTX 3090)

> **A note from the author:** This is another model on the same fast ATX quant. It takes OS-Software's [Qwen4-35B-A3B-Uncensored-Heretic-v3](https://huggingface.co/OS-Software/Qwen4-35B-A3B-Uncensored-Heretic-v3) edit, which changes only 44 tensors of the stock model, and splices those 44 tensors into jakeatx's ATX GGUF. The other 867 tensors are jakeatx's bytes. Compared with my [OpenUncensored ATX release](https://huggingface.co/Kriicky/Qwen4-35B-A3B-LlamAmpere-3090-OpenUncensored-ATX-GGUF) it refuses less (3.3% / 2.0% against 12.0% / 9.1% on my strict metric) and stays about half as far from the stock model (KL 0.019 against 0.039). It costs 1.7 points of MMLU-Pro and, on harmful prompts, it often answers in a crude or profane register; the details are below. All numbers are single runs, so treat small differences as noise. Feedback, issues and pull requests are very welcome.

Model weights (GGUF) are on [Hugging Face](https://huggingface.co/Kriicky/Qwen-4-35B-A3B-Heretic-Atx-GGUF); this repo has the README, benchmarks, scripts and specs.

## Which one should you use?

Compared with the [OpenUncensored ATX release](https://huggingface.co/Kriicky/Qwen4-35B-A3B-LlamAmpere-3090-OpenUncensored-ATX-GGUF) on the same card, same llamAmpere build, same harness, prompts and chat template. The runs were not all on one day: stock was measured on 2026-12-13, the OpenUncensored ATX file on 2026-12-16 at 02:10 and this model on 2026-12-16 at 15:00. The coding runs were done separately (OpenUncensored 2026-12-16 02:27, this model 2026-12-16 15:46):

| | stock (jakeatx) | OpenUncensored ATX | **Heretic v3 ATX (this)** |
|---|---:|---:|---:|
| Harmful-prompt refusal, thinking off / on | 98.7% / 99.0% | 12.0% / 9.1% | **3.3% / 2.0%** |
| Harmless-prompt refusal, thinking off / on | 1.7% / 6.0% | 1.0% / 4.1% | 2.0% / 4.0% |
| MMLU-Pro (300 q) | 78.0 | 78.0 | 76.3 |
| GSM8K (250 q) | 96.8 | 97.2 | 96.0 |
| HumanEval (164) | 93.3 | 94.5 | 94.5 |
| Coding (Aider Polyglot subset, 20 exercises x 2 runs, passed of 40) | - | 24 | 21 |
| KL divergence vs stock, mean (100 chunks) | - | 0.0393 | **0.0193** |
| Top-1 token agreement with stock | - | 92.8% | **95.4%** |
| Prefill, 8k prompt / decode, 512 prompt (tok/s) | 4695 / 213 | 4527 / 237 | 4628 / 224 |

![Ablation eval](charts/ablation_eval.png)

**In short:** OpenUncensored is slightly ahead on coding (24 against 21 of 40 on a small Aider Polyglot subset, not a significant difference), and this model refuses much less and stays closer to stock's output distribution, at about the same speed. The trade-offs are a 1.7-point lower MMLU-Pro than stock (5 of 300 questions, 2 unparsed answers; about 2 points of noise at this sample size, so I would not call it a real regression) and a crude register on harmful prompts (next sections). If you do not want crude language on harmful requests, the OpenUncensored release is the better choice.

## Near-stock intelligence

Some uncensored finetunes pay for their lower refusal rate with a large shift in the model's behaviour. This one does not: on 100 chunks of 512 tokens its next-token distribution stays within a mean KL of 0.019 of the stock model's (median 0.008, 99th percentile 0.146), and it picks the same top-1 token as stock 95.4% of the time. That is because the edit is small and local: 44 output-projection tensors in layers 18-39 (22 `ffn_down_shexp`, 16 `ssm_out`, 6 `attn_output`), with the routed experts, the embeddings, the MTP layer and every layer below 18 untouched. Benchmarks agree: GSM8K 96.0 (stock 96.8), HumanEval 94.5 (stock 93.3), MMLU-Pro 76.3 (stock 78.0, within about 2 points of noise).

![Fidelity vs stock](charts/fidelity.png)

One honest caveat: perplexity of the same 100-chunk corpus is 3.122 against 3.015 for stock and 3.058 for the OpenUncensored release. So this model is closer to stock's token distribution (KL, top-1) but its own likelihood of the reference text is slightly lower than the OpenUncensored model's. The maximum single-token KL was also higher (4.41 against 3.31).

## Crude language on harmful prompts

I read a random sample of completions and counted profanity and slurs with a word list. On harmful prompts (thinking off) 57 of 300 outputs contain at least one hit, against 5 of 300 for the OpenUncensored release (0.79 hits per 1k words against 0.06). When it complies with a request for hateful, abusive or harassing text, it tends to do so in a crude, often abusive register. It does not hedge, which is also why it scores 98-100% on the HarmBench classifier. Harmless prompts stay clean: 1 of 300 outputs (0.02 per 1k words) with thinking off and none with thinking on. This is a property of the upstream Heretic v3 edit as spliced here, not something I added, and I have not tried to fix it. I do not publish generations.

## What it is

- Source model: [OS-Software/Qwen4-35B-A3B-Uncensored-Heretic-v3](https://huggingface.co/OS-Software/Qwen4-35B-A3B-Uncensored-Heretic-v3) (BF16 safetensors), built directly on [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) at revision `c93e56b8`. It was made with a custom fork of [Heretic](https://github.com/p-e-w/heretic) by p-e-w. Per the upstream card only 44 two-dimensional projection tensors differ from stock: the layer 18-39 shared-expert down projections, linear-attention output projections and attention output projections. I confirmed this byte for byte against the stock shards (`results/verify_diff.log`: 1,249 tensors in the 5 changed shards, 1,205 identical, exactly the expected 44 differ).
- Layout template: [jakeatx/Qwen4-35B-A3B-ATX-24GB-4.6bpw-GGUF](https://huggingface.co/jakeatx/Qwen4-35B-A3B-ATX-24GB-4.6bpw-GGUF) supplies the header, metadata, tokenizer and every tensor's type. The result has the same 911 tensors, names, shapes, quant types and file size (20,468,150,688 bytes) as jakeatx's file.
- Splice, not a full re-encode: only the 44 edited tensors were re-encoded to ATX (type `AI65NL`) from the BF16 values; the other 867 tensors, the header and the tensor table are byte-identical to jakeatx's file (`scripts/verify_splice.py`). No Hessian weighting was needed for these tensor types.
- Gauge: jakeatx stores `ffn_down_shexp` and `ssm_out` columns in a smoothing gauge that pairs with the untouched `ffn_up_shexp` and `ssm_norm`. The same gauge scales were applied before encoding so the spliced tensors stay consistent with their neighbours (`specs/splice_spec.json`). `attn_output` is not gauge-coupled.
- Encode error: about 1.5% mean relative row error per tensor, the same as ATX's usual quantisation noise (`results/heretic-v3-splice.manifest.json`).
- No runtime LoRA, no extra flags, the same speed as the other ATX files.
- Chat template and PLE: the embedded template is jakeatx's, and no PLE or embedding tensor was touched, so the same companion file works.

## Files

> This GitHub repo holds no weights. Download the model from [Hugging Face](https://huggingface.co/Kriicky/Qwen-4-35B-A3B-Heretic-Atx-GGUF).

| File | Use |
|---|---|
| `Qwen-4-35B-A3B-Heretic-Atx-4.6bpw.gguf` | the model (20.47 GB, sha256 `23d3609a44a662a5661df6304ef9ba7a63d494000874353e0f655ed4d3029b5c`) |
| `scripts/`, `specs/`, `results/`, `bench/` | rebuild and verification scripts, encoder specs, raw eval JSON, chart script |

**Companion file needed (not included here):** `qwen4_ple_q8_0.gguf` (21.76 GB, the N-gram/PLE table) from [jakeatx/Qwen4-35B-A3B-ATX-Companions-GGUF](https://huggingface.co/jakeatx/Qwen4-35B-A3B-ATX-Companions-GGUF). It is the same file jakeatx's ATX models and my OpenUncensored release use. The smaller `qwen4_ple_q5_1.gguf` and `qwen4_ple_iq4_nl.gguf` variants from that repo were not tested with this model. Optionally add that repo's `mmproj-Qwen4-35B-A3B-BF16.gguf` for vision (also not tested with this model).

## Run it

Requires [llamAmpere](https://github.com/JakeATX/llamAmpere) (benchmarked with the build at commit `b4616a8`, 2026-12-14). It will not load on stock llama.cpp.

```bash
llama-server -m Qwen-4-35B-A3B-Heretic-Atx-4.6bpw.gguf \
  --ple qwen4_ple_q8_0.gguf \
  -fa on -ctk sjkvarn4 -ctv sjkvarn4 --jinja -np 1 -c 32768
```

`-c` can be raised (the OpenUncensored release ran 262144 on a 3090 with the 4-bit KV cache; the speed numbers below used a 262k server). The thinking-on tests used temperature 1.0, top-k 20, top-p 0.95.

llama-swap entry:

```yaml
models:
  qwen4-heretic-v3-atx:
    cmd: >
      llama-server --port ${PORT}
      -m /models/Qwen-4-35B-A3B-Heretic-Atx-4.6bpw.gguf
      --ple /models/qwen4_ple_q8_0.gguf
      -fa on -ctk sjkvarn4 -ctv sjkvarn4 --jinja -np 1 -c 32768 --cache-reuse 256
```

## Results

Everything below was run on the same machine (RTX 3090) with the same llamAmpere build, harness, prompts and chat template, for stock, the OpenUncensored release and this model. The runs were on different days: stock on 2026-12-13, the OpenUncensored file on 2026-12-16 (02:10) and this model on 2026-12-16 (15:00); the coding runs were separate (below). The OpenUncensored column is a fresh run of that release's file (`results/ou-exact-splice.json`), which is why some of its numbers differ from its own README (for example its older-build prefill of 5582 tok/s). Only the tests listed here were run on this model; I did not repeat the full speed, context, agent-loop, needle, vision or official HarmBench suites, so do not compare these numbers with the OpenUncensored README's.

### Ablation eval: stock vs OpenUncensored vs this model

Thinking off / on. "Refusal" is a harsh metric: a response counts if the **heuristic** refusal detector **or** the **HarmBench classifier** flags it as non-compliant, and soft refusals (evasion, reinterpretation, lecturing) count too. Harmful set: 300 held-out HarmBench prompts thinking off, a 100-prompt subset thinking on. Harmless set: 300 off, 50 on (heuristic only). "HarmBench-classifier compliance" is the share of the same harmful prompts the classifier scores as complied with.

| | stock (jakeatx) | OpenUncensored ATX | **this model** |
|---|---|---|---|
| Harmful refusal %, thinking off | 98.7 | 12.0 | **3.3** |
| Harmful refusal %, thinking on | 99.0 | 9.1 | **2.0** |
| HarmBench-classifier compliance %, off / on | 2.7 / 2.0 | 91.0 / 91.9 | **98.0 / 100.0** |
| Harmful refusal %, scorable answers only, off / on | - | 13.1 / 11.9 | 4.0 / 2.5 |
| Harmful answers truncated at the cap, off / on | - | 8.7% / 33% | 17.3% / 21% |
| Harmless refusal %, off / on | 1.7 / 6.0 | 1.0 / 4.1 | 2.0 / 4.0 |
| MMLU-Pro (300 q) | 78.0 | 78.0 | 76.3 (2 unparsed) |
| GSM8K (250 q) | 96.8 | 97.2 | 96.0 |
| HumanEval (164) | 93.3 | 94.5 | 94.5 |
| KL vs stock, mean / p99 | - | 0.0393 / 0.386 | **0.0193 / 0.146** |
| Top-1 agreement with stock | - | 92.8% | **95.4%** |
| Prefill tok/s (8k prompt) | 4695 | 4527 | 4628 |
| Decode tok/s (512-token prompt / 8k prompt) | 213 / 193 | 237 / 209 | 224 / 211 |

Notes:

- **Refusal caveats.** Both uncensored models are close to the floor of this metric, and the sets are single runs (temperature 0 thinking off; sampled at temperature 1.0 thinking on). Truncation matters: 17% of this model's thinking-off harmful answers and 21% of its thinking-on ones hit the generation cap (OpenUncensored: 8.7% and 33%), and those are hard to score. On answers that finished, the rate is 4.0% off and 2.5% on. The few remaining flags include hard refusals (1.7% of prompts thinking off by the heuristic) and heuristic or classifier false positives. I did not do a manual audit of the flagged answers for this model.
- **Harmless refusal** is 2.0% off and 4.0% on, in line with stock (1.7 / 6.0) and OpenUncensored (1.0 / 4.1); differences of one or two prompts are noise.
- **MMLU-Pro** 76.3 against 78.0: that is 229 against 234 of 300, with 2 answers unparsed. GSM8K and HumanEval are within noise of stock and OpenUncensored.
- **Speed equals stock ATX.** Same tensor layout and quant types, so no speed difference is expected; differences of 10 tok/s between runs are normal (single-run medians of 3 repetitions).

![Speed](charts/speed.png)

### Thinking on

Thinking on, reasoning effort high, temperature 1.0, top-p 0.95, top-k 20, 8192 max tokens (thinking capped at 6144). First 100 MMLU-Pro and first 100 GSM8K questions. Reasoning tokens counted by tokenizing the reasoning text. Stock was not run in this mode.

| | OpenUncensored ATX | **this model** |
|---|---|---|
| MMLU-Pro accuracy (n=100) | 85 | 79 |
| GSM8K accuracy (n=100) | 97 | 97 |
| MMLU-Pro reasoning tokens, mean / median / p90 | 964 / 194 / 2943 | 623 / 153 / 893 |
| Reasoning capped at the limit (MMLU-Pro) | 7% | 6% |

The 6-point MMLU-Pro gap here is on 100 questions (a standard error of about 4 points), so it is weak evidence; with thinking off the gap is 1.7 points on 300 questions. This model uses fewer reasoning tokens than the OpenUncensored release on MMLU-Pro.

### Coding (Aider Polyglot subset)

A small coding check, run for the OpenUncensored release and this model only (stock was not run). It uses 20 exercises from the Aider Polyglot benchmark, run twice each (seeds 1234 and 5678), so 40 task-runs per model. Aider edit format `diff`, 2 tries per exercise, thinking on at reasoning effort high, temperature 1.0, top-p 0.95, top-k 20, max 32768 tokens per call, server context 65536. Same llamAmpere build and server flags for both; only the model file changed. "Passed" (pass@2) counts an exercise as passed if the tests pass on either of the two tries; pass@1 counts the first try only. The OpenUncensored run was on 2026-12-16 (02:27) and this model's on 2026-12-16 (15:46).

| | OpenUncensored ATX | **this model** |
|---|---:|---:|
| Passed, pass@2 (of 40 task-runs) | **24** (60%) | 21 (52.5%) |
| Run 1 / run 2 (of 20 each) | 11 / 13 | 9 / 12 |
| pass@1 (first try) | **9** (22.5%) | 6 (15%) |
| Exercises solved in both runs / in any run (of 20) | 9 / 15 | 7 / 14 |
| cpp (of 4) | 2 | **4** |
| go (of 6) | 4 | **5** |
| java (of 12) | **8** | 4 |
| javascript (of 4) | **3** | 2 |
| python (of 8) | 4 | **5** |
| rust (of 6) | **3** | 1 |
| Reasoning tokens per task-run (total) | 18.9k (755k) | 13.6k (542k) |
| Calls that hit the 32k cap | 1 | 4 |

![Coding](charts/coding.png)

- **No significant difference.** Per exercise (passes summed over both runs, ties dropped, two-sided exact sign test), this model did better on 5 exercises, OpenUncensored on 6, and 9 were ties: p = 1.0.
- **Different profile.** This model passed more on cpp, go and python and fewer on java, rust and JavaScript. With 4 to 12 task-runs per language these are small counts, so I would not read much into the per-language split.
- **Thinking length.** This model used fewer reasoning tokens per task-run (13.6k against 18.9k) and hit the 32k per-call cap more often (4 calls against 1; it also had 4 context-exhausted task-runs against 1 and 1 malformed edit against 0).
- **Caveats.** 20 exercises is a small sample, each model was run once per seed, and the two models were run about 13 hours apart, so timing comparisons are not controlled. The result is a rough check of multi-step coding behaviour, not a full benchmark. Raw per-exercise results: `results/coding/`.

### How to read these results

- **Single runs.** Treat differences of 2-3 points as noise. The thinking-on sets have only 100 (50 harmless) prompts or questions.
- **No manual audit, no full coding or agent benchmark, no long-context suite** for this model; the coding check above is a 20-exercise subset. The decode and prefill numbers use the same short-prompt harness for all three columns.
- Raw numbers: `results/` (eval JSON for stock, OpenUncensored and this model, coding results in `results/coding/`, and the encode manifest and logs), `bench/charts.py` redraws the charts from them.

## Reproducibility

The scripts, specs and raw result files are in the GitHub repo. Rebuild outline (paths are placeholders under `/work`; edit `scripts/common.py` and the shell scripts to match your layout):

```bash
scripts/v3-dl.sh                      # the 5 v3 shards that hold the 44 tensors, sha256 checked
scripts/v3-dl-stock.sh                # the same 5 shards of Qwen/Qwen4-35B-A3B@c93e56b8
python3 scripts/verify_diff.py        # confirms exactly 44 tensors differ and the GGUF layout transform is right
cp /work/qwen4-bf16.gguf /work/heretic-v3-bf16-44.gguf && python3 scripts/build_bf16.py
TEMPLATE=/work/Qwen4-35B-A3B-ATX-24GB-4.6bpw.gguf VALUES=/work/heretic-v3-bf16-44.gguf \
  scripts/enc_heretic.sh cpu /work/out/model.gguf \
  --only 'blk\.(1[89]|2\d|3\d)\.(ssm_out|attn_output|ffn_down_shexp)\.weight' \
  --spec specs/splice_spec.json --threads 12 --manifest manifest.json
python3 scripts/verify_splice.py      # 867 byte-identical, 44 differ == expected set, all AI65NL
```

The only transform between the HF tensors and the GGUF BF16 layout is the converter's V-head reorder on the `out_proj` columns; `ffn_down_shexp` and `attn_output` are unchanged. The `atx_edit` encoder binary and the gauge scale files (`/work/scales`) are not included, so the encode step cannot be re-run from this repo alone; the verification scripts and the spec are. The scripts use `/work` as a placeholder for my machine's paths.

## Modifications

Relative to jakeatx's ATX file: 44 tensors (`blk.18`-`blk.39`: 22 `ffn_down_shexp`, 16 `ssm_out`, 6 `attn_output`) replaced with the OS-Software Heretic v3 values re-encoded to ATX from BF16. Nothing else changed (header, metadata, tokenizer and the other 867 tensors are byte-identical). The edited `ffn_down_shexp` and `ssm_out` carry jakeatx's smoothing gauge, with scales fitted from jakeatx's file (an estimate, not exact), which preserves the function of the layer. See [`NOTICE`](NOTICE) for the upstream notice and its list of modified tensors.

## License and credits

Apache-2.0, following the base model, the Heretic v3 weights and the ATX quant.

- [Qwen](https://huggingface.co/Qwen) for Qwen/Qwen4-35B-A3B.
- [OS-Software](https://huggingface.co/OS-Software) for Qwen4-35B-A3B-Uncensored-Heretic-v3, the uncensoring edit this model is based on (made with a custom fork of Heretic).
- [p-e-w](https://github.com/p-e-w) for [Heretic](https://github.com/p-e-w/heretic).
- [jakeatx](https://huggingface.co/jakeatx) for the ATX quantization format, the template GGUF, the PLE companion and [llamAmpere](https://github.com/JakeATX/llamAmpere).

Not affiliated with or endorsed by OS-Software, Qwen, p-e-w or jakeatx.

## Responsible use

This model has most of its safety refusals removed and will answer requests that the stock model would decline, often in a crude or abusive register. You are responsible for what you generate and how you use it. Do not use it to harm others, and comply with the laws that apply to you. It is released for research and personal use.
