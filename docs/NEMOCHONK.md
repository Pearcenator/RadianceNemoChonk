# NemoChonk-Nano-95B-A7B on Radiance

This branch adds [mistralai/NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) (architecture `mistrallarge5`) to Radiance 2.10.1. The converted container and the draft files are at [gostar77/NemoChonk-Nano-95B-A7B-Preview-radiance](https://huggingface.co/gostar77/NemoChonk-Nano-95B-A7B-Preview-radiance).

What the branch adds, in `arch/mistrallarge5` and the kernel libraries:
- **The model:** GDP linear attention, sparse MQA with the lightning indexer, the latent MoE (MXFP4 routed experts, BF16 everything else, nothing re-quantised), the wide residual, the Pixtral vision tower, tool calls, and Mistral-native conversion (`rad-convert`).
- **Tensor parallelism:** TP1, TP2 and TP4 over the exact wire, with the shared expert and the dense FFN split across ranks and the latent and shared-expert reductions merged into one collective (`all_reduce2`).
- **MTP speculative decoding:** coupled drafting with adaptive depth (`--draft-coupling on --draft-depth adaptive`), a frequency-ranked draft vocabulary (plugin option `draft-vocab`), and an int8 draft head from a weight sidecar (`--weight-sidecar`). Verification always uses the trunk's BF16 head, so output is unchanged.
- **Decode launches:** chained, with fused wide-residual junctions.

## Serving

```sh
export RADIANCE_HOME=$PWD/build/radiance_home
export RADIANCE_PLUGIN_OPTIONS="{ mistrallarge5: { draft-vocab: /path/to/draft-vocab.txt } }"
build/bin/radiance --model nemochonk-nano-95b-a7b-preview-native.rad \
  --weight-sidecar draft-sidecar.rad --served-model-name nemochonk-nano-95b-a7b \
  --tp 2 --tp-wire exact --kv-cache-dtype fp8 \
  --placement expert_tiered --vision-tower-placement ram --host-pool-mib 24000 \
  --max-num-seqs 4 --max-model-len 262144 --max-num-batched-tokens 4096 --prefill-span 8 \
  --prefix-cache-mib 4096 --prefix-resume nearest --checkpoint-policy tip-only --checkpoint-slots 16 \
  --num-speculative-tokens 4 --draft-coupling on --draft-depth adaptive
```

`--kv-cache-dtype fp8` is the checkpoint's own KV format. Use `--tp 4` on four cards (the whole model fits in VRAM) or drop `--tp` for one card with a larger `--host-pool-mib`.

## Benchmarks

Measured 2026-12-18 on AMD Radeon AI PRO R9700 cards (32 GiB, `gfx1201`, peer-to-peer through a PCIe switch), Radiance [`feat/nemochonk`](https://github.com/constantix/radiance-nemochonk).

Benchmark settings (the same for every TP size, as the benchmark recorded them):
- **Corpus:** v1.0, 5 passes per category, temperature 1.0, cold prefix cache (a nonce per request), 65,536-token context.
- **Engine:** `--tp-wire exact`, `--placement expert_tiered`, `--vision-tower-placement ram`, `--host-pool-mib 24000`, `--max-num-seqs 4`, `--max-num-batched-tokens 4096`, `--prefill-span 8`, `--prefix-cache-mib 4096`, `--prefix-resume nearest`, `--checkpoint-policy tip-only`, `--checkpoint-slots 16`.
- **Speculative decoding:** `--num-speculative-tokens 4 --draft-coupling on --draft-depth adaptive`, with the draft vocabulary and the int8 draft head below.

| | TP1 | TP2 | TP4 |
|---|---:|---:|---:|
| Combined decode, single stream (tok/s, weighted across categories) | 77.2 | 150.2 | 214.7 |
| Total throughput at 4 concurrent requests (tok/s) | 92.7 | 330.1 | 485.0 |
| Prefill at 64,000 tokens (tok/s, median) | 3,222 | 6,032 | 7,797 |
| Time to first token, p50 (ms, single stream) | 374 | 73 | 54 |
| Gap between stream updates, p99 (ms) | 45.2 | 19.0 | 13.2 |
| Requests succeeded at 4 concurrent | 48 / 48 | 48 / 48 | 48 / 48 |

TP1's total throughput peaked at 94.6 tok/s with 2 concurrent requests; TP2 and TP4 peaked at 4.

Median single-stream decode by category (tok/s):

| Category | TP1 | TP2 | TP4 |
|---|---:|---:|---:|
| json | 85.2 | 172.0 | 254.5 |
| file edit | 87.3 | 163.6 | 239.1 |
| math | 84.7 | 158.2 | 237.5 |
| summarization | 79.9 | 163.2 | 227.8 |
| code | 77.9 | 153.5 | 208.9 |
| reasoning | 69.8 | 142.9 | 210.0 |
| chat | 67.0 | 137.8 | 189.1 |
| prose | 68.9 | 114.1 | 167.8 |

Speculative decoding is lossless: the trunk verifies every drafted token with its own BF16 head, so greedy output is token-identical to `--num-speculative-tokens 0` (checked at TP1, TP2 and TP4).
