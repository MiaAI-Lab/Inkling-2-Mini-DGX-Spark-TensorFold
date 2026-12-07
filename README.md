<h1 align="center">Inkling 2 Mini on one DGX Spark (TensorFold)</h1>

<p align="center">
  <sub>by <a href="https://x.com/MiaAI_lab">Mia's AI Lab</a></sub>
  <br>
  <sub><b>Recipe v3.5</b> · 2026-11-30 · patches <code>0001</code>–<code>0050</code></sub>
  <br><br>
  <a href="https://github.com/sponsors/MiaAI-Lab" target="_blank" rel="noopener noreferrer" style="display:inline-block;margin:0 8px;vertical-align:middle;"><img src="https://img.shields.io/badge/Sponsor%20me%20on%20GitHub-181717?style=for-the-badge&logo=githubsponsors&logoColor=white" alt="Sponsor me on GitHub" height="28" style="height:28px;width:auto;vertical-align:middle;border:0;" /></a>
  <a href="https://x.com/MiaAI_lab" target="_blank" rel="noopener noreferrer" style="display:inline-block;margin:0 8px;vertical-align:middle;"><img src="https://img.shields.io/badge/Follow%20me%20on%20X-000000?style=for-the-badge&logo=x&logoColor=white" alt="Follow Mia on X" height="28" style="height:28px;width:auto;vertical-align:middle;border:0;" /></a>
</p>

<p align="center">
  <img src=".github/spark.webp" alt="Inkling 2 Mini on DGX Spark (TensorFold)" width="100%" />
</p>

Serve **[Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini)** on a single **NVIDIA DGX Spark** (GB10, `sm_121`, 128 GB
unified memory) through an OpenAI-compatible API (plus a `/v1/messages` Messages-format endpoint). It runs [TensorFold](https://github.com/ashhart/TensorFold)'s Zig engine
(`tensorfold-native`, Jürgen Schmied's Inkling 2 Mini CUDA engine at [PR #4441](https://github.com/ashhart/TensorFold/pull/4441), commit
`dc2ca8a1`) plus `patches/0001`–`0050` (**v3.5**) and `0051`–`0064` in NVIDIA's PyTorch container. It has native CUDA vision (`inkling2_vision`: PNG, JPEG, WebP) and
structured output and tool calling (`libtfgrammar.so`).

> **New in v3.5:** patch `0050`, the stray-call rescue, by professorpalmer ([kintsugi-method](https://github.com/professorpalmer/kintsugi-method/)). When a request declares no tools and the model writes its code as a tool call anyway, you now get it back as code you can run. In long agent tests it went from 3 of 384 checkpoints passing to 130 of 384. Details and results: [docs/patch-0050-stray-call-rescue.md](docs/patch-0050-stray-call-rescue.md).

- **Model:** a looped mixture of experts.
  - 26.4B parameters in total, 3.4B active (~5.4B effective).
  - 24 physical layers; the middle 12 run 3×, so a token takes 48 visits.
  - Each layer routes a token to 8 of 128 experts.
  - Attention: 40 visits use a 1,024-token sliding window, 8 attend the whole context.
  - Vision: a 23-layer `inkling2_vision` ViT encoder (0.59 GiB bf16).
  - Checkpoint: NVIDIA ModelOpt, with NVFP4 experts (layers 0–19) and MXFP8 (20–23). Its bf16 MTP module (`mtp.safetensors`) is the DSpark
    drafter (`DRAFTER=dspark`).
- **Default drafter:** [`incoai/Inkling-2-Mini-DFlash2`](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2), a DFlash 2 block-diffusion
  draft model (5 layers, 0.49B parameters, Apache-2.0).
  - Pinned at revision `4f9088ea`, downloaded into `$HOME/models/hf/Inkling-2-Mini-DFlash2` by `scripts/fetch.sh drafter` (~1 GB), then
    SHA-256 verified.
  - One pass drafts a block of 7 tokens. It reads the target's visits 5, 23, 41 and the final norm, keeps each position's 16 best tokens from
    the target's head, and its candidate selector picks one path. Sampled requests pick with the target sampler's own keyed noise.
  - Patch `0018` runs it natively in the engine (`--drafter /models/draft`). The target verifies every draft, so replies are unchanged.
- **Default checkpoint:** upstream `thinkingmachines/Inkling-2-Mini`.
  - Pinned at revision `7a67ae23` and downloaded into `$HOME/models/hf/Inkling-2-Mini` by `scripts/fetch.sh`, then SHA-256 verified.
  - `RERISKED=1` serves a local [`Inkling-2-Mini-Derisked`](https://huggingface.co/Blackfrost-AI/Inkling-2-Mini-Derisked) folder instead. It is
    never downloaded automatically. It is a behaviorally modified derivative with most safety refusals removed, so treat its output as
    untrusted data.
  - Blackfrost's [deployment kit](https://huggingface.co/Blackfrost-AI/Inkling-2-Mini-Derisked/blob/main/deployment-kit/AGENT_INSTRUCTIONS.md)
    ships only for vLLM. This recipe matches it on TensorFold: vLLM's `reasoning_effort` and `reasoning` output field, the SHA-256 checks, and
    the readiness gate.
- **Default serving config:**
  - **262,144** tokens a stream (the model's limit is 1,048,576) and **8** concurrent streams.
  - `fp8` KV cache, the DFlash2 drafter (`DRAFTS=1`, `DRAFTER=dflash2`) and native CUDA vision (`VISION=1`).
  - Structured output and `tool_choice`.
  - FP8 attention projections (`TF_INKLING2_ATTN_FP8=1`), Blackwell native FP4/MXFP8 prefill tensor cores (`TF_INKLING2_PREFILL_TC=1`), and FP8 tensor-core prompt attention projections (`TF_INKLING2_ATTN_FP8_TC=1`).
- **One command:** `./start.sh` downloads the weights, builds the `sm_121` image on the first run and starts the server; `./stop.sh` stops it.

## Performance

### sparkDash (DFlash2, v3: patches `0001`–`0049`)

Measured with [sparkDash](https://github.com/MiaAI-Lab/sparkDash/) on one **NVIDIA DGX Spark** (GB10, `sm_121`). Settings:
`Inkling-2-Mini-Derisked`, `CONTEXT=262144`, `PARALLEL=8`, `KV_DTYPE=fp8`, `DRAFTS=1` (`DRAFTER=dflash2`), `TF_INKLING2_ATTN_FP8=1`,
`TF_INKLING2_PREFILL_TC=1`, `TF_INKLING2_ATTN_FP8_TC=1`.

#### Prefill

| Context | tok/s | TTFT | Prompt tokens |
| --- | ---: | ---: | ---: |
| 4k | **6,953.5 tok/s** | 772 ms | 4,128 |
| 8k | **6,458.4 tok/s** | 1.46 s | 8,225 |
| 16k | **6,157.6 tok/s** | 2.84 s | 16,414 |
| 32k | **5,624.8 tok/s** | 5.73 s | 32,802 |
| 64k | **5,432.9 tok/s** | 12.46 s | 65,568 |
| 128k | **4,576.9 tok/s** | 28.98 s | 131,107 |

#### Decode (Prose, `temp 0.7` · thinking on · `top_k 20` · DFlash2 drafts)

| Streams | Prose agg | Prose / stream | TTFT |
| --- | ---: | ---: | ---: |
| ×1 | **72.5 tok/s** | 72.5 tok/s | 77 ms |
| ×2 | **99.7 tok/s** | 50.0 tok/s | 322 ms |
| ×4 | **149.8 tok/s** | 39.2 tok/s | 412 ms |
| ×8 | **229.9 tok/s** | 30.5 tok/s | 784 ms |

**Derisked vs regular checkpoint:** the 72.5 tok/s single-stream prose figure is reached only with the `Inkling-2-Mini-Derisked`
checkpoint. The regular upstream `Inkling-2-Mini` checkpoint (`RERISKED=0`) reaches about **69 tok/s** at ×1 prose on the same build
and settings.

### v3 (`patches/0001`–`0049`) — Zero Quality Loss

Measured on one **NVIDIA DGX Spark** (GB10, `sm_121`) with `CONTEXT=262144` (`pre1`) / `65536` (`dec8`), `KV_DTYPE=fp8`, `DRAFTS=1` (`DRAFTER=dflash2`), `TF_INKLING2_ATTN_FP8=1`, `TF_INKLING2_PREFILL_TC=1`, `TF_INKLING2_ATTN_FP8_TC=1` (4-arm A-B-B-A):

| Workload | v1 (`0001`–`0030`) | v2 (`0001`–`0044`) | **v3 (`0001`–`0049`)** | v3 vs v1 |
| --- | ---: | ---: | ---: | ---: |
| Prefill `4k` | 3,929 tok/s | 5,186 tok/s | **5,818 tok/s** | **+48.1%** |
| Prefill `8k` | 3,985 tok/s | 5,472 tok/s | **6,235 tok/s** | **+56.5%** |
| Prefill `32k` | 3,803 tok/s | 5,317 tok/s | **6,046 tok/s** | **+59.0%** |
| Prefill `128k` | 3,030 tok/s | 4,221 tok/s | **4,668 tok/s** | **+54.1%** |
| Decode ×1 (`T=0.7`, `top_k=20`, thinking) | 63.6 tok/s | 72.3 tok/s | **73.9 tok/s** | **+16.2%** |
| Decode ×2 (agg) | 85.2 tok/s | 92.8 tok/s | **95.7 tok/s** | **+12.3%** |
| Decode ×4 (agg) | 121.7 tok/s | 135.6 tok/s | **137.1 tok/s** | **+12.7%** |
| Decode ×8 (agg) | 169.9 tok/s | 193.5 tok/s | **193.5+ tok/s** *(+2.43% fixed-token)* | **+13.9%+** |
| Decode ×8 (`T=1.0`, `top_k=0`, thinking) | 153.2 tok/s | 171.1 tok/s | **174.3 tok/s** | **+13.8%** |

**Zero quality loss verified (v3):**
- Every patch in `0045`–`0049` is **bit-identical** (`0045`, `0047`, `0048`, `0049`) or **planner-only** (`0046`), preserving exact greedy outputs and the exact target sampling distribution.
- **`tools/exact.py` (6/6 PASS):** `bf16` and `fp8` KV cache × pads `0`, `3k`, and `24k` — drafted, `"draft": false`, and concurrent replies match token for token.
- **Exact-law unit tests (`zig test mini_bv.zig`):** **10/10 PASS** (exact enumeration and Monte Carlo verification of Block Verification & full-vocabulary compressed rows).
- **Token SHA parity:** bit-identical reply SHAs across `plain1`, `greedy1`, and all `pre4k`–`pre128k` prompts.

### sparkDash (DFlash2, patches `0001`–`0030`)

Measured with [sparkDash](https://github.com/MiaAI-Lab/sparkDash/) on one **NVIDIA DGX Spark** (GB10, `sm_121`). Settings:
`Inkling-2-Mini-Derisked`, `CONTEXT=262144`, `PARALLEL=8`, `KV_DTYPE=fp8`, `DRAFTS=1` (`DRAFTER=dflash2`), `TF_INKLING2_ATTN_FP8=1`,
`TF_INKLING2_PREFILL_TC=1`, `TF_INKLING2_ATTN_FP8_TC=1`.

#### Prefill

| Context | tok/s | TTFT | Prompt tokens |
| --- | ---: | ---: | ---: |
| 4k | **4,344.1 tok/s** | 1.12 s | 4,133 |
| 8k | **4,043.1 tok/s** | 2.20 s | 8,225 |
| 16k | **3,918.3 tok/s** | 4.36 s | 16,414 |
| 32k | **3,772.3 tok/s** | 8.86 s | 32,800 |
| 64k | **3,464.4 tok/s** | 19.09 s | 65,570 |
| 128k | **2,977.7 tok/s** | 44.20 s | 131,106 |

#### Decode (Prose, `temp 0.7` · thinking on · `top_k 20` · DFlash2 drafts)

| Streams | Prose agg | Prose / stream | TTFT |
| --- | ---: | ---: | ---: |
| ×1 | **64.3 tok/s** | 64.3 tok/s | 71 ms |
| ×2 | **99.0 tok/s** | 50.1 tok/s | 306 ms |
| ×4 | **128.5 tok/s** | 34.6 tok/s | 376 ms |
| ×8 | **196.4 tok/s** | 26.0 tok/s | 722 ms |

### DFlash2 vs DSpark decode

Same engine build (patches `0001`–`0018`) and server settings on one DGX Spark, only `--drafter` changed: `Inkling-2-Mini-Derisked`,
`CONTEXT=262144`, `PARALLEL=8`, `KV_DTYPE=fp8`, `TF_INKLING2_ATTN_FP8=1`, `TF_INKLING2_PREFILL_TC=1`, thinking on. Requests: `temperature 0.7`,
`top_k 20`, 512 tokens, eight different prompts. Aggregate decode tok/s (sum of the streams' decode rates), median of 2 runs.

| Streams | Prose DSpark | Prose **DFlash2** | Code DSpark | Code **DFlash2** |
| --- | ---: | ---: | ---: | ---: |
| ×1 | 46.3 | **52.1** (+13%) | 54.4 | **74.3** (+37%) |
| ×2 | 68.0 | **84.6** (+24%) | 63.4 | **111.1** (+75%) |
| ×4 | 96.6 | **115.6** (+20%) | 129.2 | **159.2** (+23%) |
| ×8 | 136.5 | **168.1** (+23%) | 190.0 | **237.5** (+25%) |

- **Tokens a round** at ×1–×8 (the drafter before its NVFP4 head and chances): **2.48** for DFlash2 (59.7% of drafts accepted), 1.75 for DSpark
  (51.7%).
- **Greedy, thinking off** (`temperature 0`, 1,024 tokens), the same harness: one stream does 106.7 tok/s on code and 65.1 on prose, two
  streams 154.0 and 97.6, six streams 243.3 and 163.3.
- **The NVFP4 head and calibrated chances** (after [tonyd2wild](https://github.com/tonyd2wild)'s patch, see Credits) add +33% (code) and +18% (prose) for one greedy stream and +20%
  (code) for one stream at `temperature 0.7`. With two streams or more they change nothing; that's where the chances switch off.

### sparkDash (DSpark)

Measured with [sparkDash](https://github.com/MiaAI-Lab/sparkDash/) before DFlash2, on one **NVIDIA DGX Spark** (GB10, `sm_121`). Settings:
`Inkling-2-Mini`, `CONTEXT=262144`, `PARALLEL=8`, `KV_DTYPE=fp8`, `DRAFTS=1` (DSpark), `TF_INKLING2_ATTN_FP8=1`, `TF_INKLING2_PREFILL_TC=1`.
Prefill doesn't depend on the drafter.

#### Prefill

| Context | tok/s | TTFT | Prompt tokens |
| --- | ---: | ---: | ---: |
| 4k | **3,497.1 tok/s** | 1.34 s | 4,131 |
| 8k | **3,343.6 tok/s** | 2.62 s | 8,224 |
| 16k | **3,252.5 tok/s** | 5.21 s | 16,415 |
| 32k | **3,072.2 tok/s** | 10.84 s | 32,802 |
| 64k | **2,749.6 tok/s** | 24.01 s | 65,573 |
| 128k | **2,267.3 tok/s** | 57.99 s | 131,106 |

#### Decode (`temp 0.7` · thinking on · `top_k 20` · DSpark drafts)

| Streams | Prose agg | Prose / stream | Prose TTFT | Code agg | Code / stream | Code TTFT |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ×1 | **48.3 tok/s** | 48.3 tok/s | 71 ms | **56.1 tok/s** | 56.1 tok/s | 183 ms |
| ×2 | **74.9 tok/s** | 37.6 tok/s | 312 ms | **86.5 tok/s** | 46.5 tok/s | 216 ms |
| ×4 | **106.1 tok/s** | 27.9 tok/s | 366 ms | **108.5 tok/s** | 31.6 tok/s | 407 ms |
| ×8 | **145.0 tok/s** | 20.1 tok/s | 697 ms | **149.4 tok/s** | 24.6 tok/s | 755 ms |

## Checks

**DFlash2 (patches `0001`–`0018`, `DRAFTER=dflash2`)**, with the defaults (`CONTEXT=262144`, `PARALLEL=8`, `KV_DTYPE=fp8`, `DRAFTS=1`). The image
`./start.sh` built served the live checks:

- **`tools/exact.py`**: **PASS** at pads 0, 3k and 24k (551–594 drafts accepted). Serial drafted, `"draft": false` and 6-way concurrent replies
  match on every prompt. The live image repeated it at 3k.
- **`tools/prompt_reuse.py`** (30k, 4 follow-up turns, another conversation in between): **PASS**. Each follow-up reused 99.4%–99.5% of its
  prompt, with a 0.22 s warm prefill.
- **200k-token needle** (199,951 prompt tokens, `max_tokens=512`): **PASS** at 10% and 90% depth (`warm-library-4557`). These ran with the
  prompt resumed from the cache, which drafts from a context that starts mid-prompt.
- **Structured output and `tool_choice`** (live image): **PASS**, 10/10. Covers `json_schema` (greedy, sampled, thinking off), `json_object`,
  `required`, a named function, `auto`, `guided_regex` and `guided_choice`.
- **Vision** (live image, `VISION=1`): **PASS**. Three PNGs drafted equal `"draft": false`, and 4 requests at once equal serial ones.
- Startup smoke test and the Derisked readiness check: **PASS**.

**Additional GB10 checks on `0001`–`0064`** (native `sm_121` build):
- With MiaAI's FP8 settings, DFlash2, four slots, a 32,768-token window and prompt caching off, the engine reported
  **27.7 s** with one loader thread before the comparison, **14.2 s** with default parallel loading,
  and **28.8 s** with one thread afterward. Both greedy prompts returned identical content,
  reasoning, finish reasons and logprob rows across those launches and the copy-extension launch.
- With shared BF16 KV, DFlash2, copy extension enabled, eight slots, a 262,144-token window and a 16 GiB prompt cache,
  an auto-selected call streamed 33 argument fragments that assembled into valid JSON. The next-turn
  resume reused 870 cached prompt tokens and returned the expected answer.

**Patches `0001`–`0060`** (the image `scripts/prepare.sh` built from them), exact settings (`KV_DTYPE=bf16`,
`TF_INKLING2_ATTN_FP8=0`, `TF_INKLING2_PREFILL_TC=0`, `TF_INKLING2_ATTN_FP8_TC=0`), `PARALLEL=8`:

- **Default drafter (DFlash2), `CONTEXT=131072`:** `tools/exact.py` **PASS** at pads 0 and 3k (716 / 692 drafts accepted);
  `logprobs` on completions (`logprobs: 5`) and chat (`top_logprobs: 3`, greedy and sampled) **PASS**; the per-depth counters of a
  reply equal the `/metrics` deltas; `tools/prompt_reuse.py` 12k × 3 **PASS** (98.7% resumed). With `TF_INKLING2_RESUME_TRACE=1`,
  the six 3k repeats and all three follow-ups drafted from their slot's kept DFlash2 ring (`0059`); prefixes shorter than 64
  rows start cold.
- **DFlash2 with `SHARED_KV=1`, `CONTEXT=262144`, `--prompt-cache-gib 20`:** `tools/exact.py` **PASS** at pad 3k (693 accepted);
  logprobs **PASS**; `tools/prompt_reuse.py 12000 3 --other` **PASS**, and the three follow-ups drafted from their kept
  DFlash2 ring although another conversation with the same system prompt ran in between (`0059`).
- **`DRAFTER=hybrid SHARED_KV=1`, `CONTEXT=262144`, `--prompt-cache-gib 20`:** `tools/exact.py` **PASS** at pads 0 (DFlash2)
  and 3k (DSpark) (723 / 544 drafts accepted); logprobs **PASS**; `tools/prompt_reuse.py 12000 3 --other` **PASS**, the
  long follow-ups resumed DSpark's context from the stash (`0056`, `0058`).
- **The defaults** (`KV_DTYPE=fp8`, `TF_INKLING2_ATTN_FP8=1`, `TF_INKLING2_PREFILL_TC=1`, `TF_INKLING2_ATTN_FP8_TC=1`, DFlash2,
  `CONTEXT=262144`): `tools/exact.py` **PASS** at pads 0 and 3k; logprobs **PASS**; greedy replies (1 and 8 at once, 512 tokens)
  have the same text as those of the `0001`–`0050` image, at the same decode speed (one stream 72.7 / 72.0 / 71.9 tok/s, eight
  186.2 / 187.9 / 186.7 tok/s aggregate; this image / `0001`–`0050` / this image).

**DSpark (patches `0001`–`0017`)**, the same defaults:

- **`tools/exact.py`** (pads 0, 3k and 24k): **PASS**. Every prompt matches across serial drafted, `"draft": false` and 6-way concurrent replies
  (494–503 drafts accepted).
- **`tools/prompt_reuse.py`** (30k, 4 follow-up turns, another conversation in between): **PASS**. Each follow-up reused 99.4%–99.5% of its prompt
  from the cache, with a 0.22 s warm prefill.
- **200k-token needle in a haystack** (199,951 prompt tokens, `max_tokens=512`): **PASS** at 10%, 50% and 90% depth (`warm-library-4557`; ~106 s
  cold prefill).
- **Structured output and `tool_choice`**: **PASS**, 10/10, with valid JSON and tool calls across greedy and sampled draws, and no HTTP 500s.
  Covers `json_schema`, `json_object`, `guided_regex`, `guided_choice`, `required` and a named function.
- **Vision**: **PASS**, 17/17.
  - PNG: solid colour, RGBA alpha, two images in order, and a 3000×2000 image (downscaled).
  - JPEG: text, shapes and EXIF orientation. WebP: text.
  - Images with `json_schema` and with `tool_choice: "required"`.
  - Streamed replies equal whole ones, drafted equal `"draft": false`, 4 requests at once.
  - A corrupt image returns HTTP 400.
- **Lossy defaults, task accuracy:** a 734-problem set covers arithmetic, word problems, code tracing, logic, record lookups at 8k–120k tokens
  and two-record sums. It scored **732/734** with `TF_INKLING2_PREFILL_TC=1` and with `0`. Teacher-forced top-1 agreement of the tensor-core
  prefill with the exact path is 96.3%.

## Requirements

- An **NVIDIA DGX Spark** (or another GB10 system with 128 GB of unified memory, aarch64), with nothing else large in memory.
  - Loading takes about 25 GiB, and each stream holds its whole window from the start.
  - `start.sh` stops before launching when `MemAvailable` is below what the settings need (`MEM_NEED_GIB`; `MEM_CHECK=0` starts anyway).
- Docker with the NVIDIA Container Toolkit, and your user in the `docker` group.
- ~40 GB free under Docker's root for the image, plus ~20 GB for the checkpoint and ~1 GB for the DFlash2 draft model.

## Quick start

```bash
git clone https://github.com/MiaAI-Lab/Inkling-2-Mini-DGX-Spark-TensorFold.git
cd Inkling-2-Mini-DGX-Spark-TensorFold
./start.sh
```

On the first run, `./start.sh` does five things:
1. Downloads `thinkingmachines/Inkling-2-Mini` (~18.8 GB) and `incoai/Inkling-2-Mini-DFlash2` (~1 GB), both resumable.
2. Builds `tensorfold-inkling2:c4-dc2ca8a`, with the kernels embedded in the binary for `sm_121`.
3. Verifies the checkpoint's and the draft model's SHA-256 once.
4. Launches the server on port `8888`.
5. Runs a smoke test.

Override settings with environment variables or a `.env` file next to `start.sh`.

```bash
curl -s http://<spark-address>:8888/v1/models

curl -s http://<spark-address>:8888/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "Inkling-2-Mini",
  "messages": [{"role": "user", "content": "Write a Python fibonacci function."}],
  "max_tokens": 2000
}'
```

```bash
./start.sh restart                  # restart (validates args before stopping)
RERISKED=1 ./start.sh restart       # serve the local Inkling-2-Mini-Derisked folder
PARALLEL=4 ./start.sh restart       # fewer streams, more prompt cache
./stop.sh                           # stop the container
docker logs -f inkling2-mini-tf     # follow server logs
curl -s http://<spark-address>:8888/health
```

- `FOREGROUND=1 ./start.sh` stays attached.
- `DRY_RUN=1 ./start.sh` prints the `docker run` command without changing anything.
- Extra arguments pass straight to `tensorfold-native serve` (`./start.sh restart --context 131072`).

## Native Windows (RTX Spark N1X)

`windows\` builds and serves the same engine natively on Windows 11 on ARM (an NVIDIA RTX Spark N1X, `sm_121` like
GB10), without Docker or WSL: TensorFold at `TF_REF` plus `patches\*.patch`, compiled with Zig and MSVC. The pins come
from `scripts/config.sh` and `scripts/fetch.sh`. Patches `0051` and `0052` are what Windows needs: the timing reads
in `mini_backend.zig`, `mini_dflash.zig` and `mini_dspark.zig` go through TensorFold's `sys.c` (the UCRT has no
`clock_gettime`), and the DXGI adapter listing in `device/read.zig` gets the `@alignCast` that ARM64 function pointers
need. On Linux neither changes anything.

You need, once:
- **Visual Studio Build Tools 2022** with the C++ workload and the ARM64 tools; open PowerShell with its environment
  (`vcvarsall.bat arm64`).
- **Zig 0.17.0** (`zig-aarch64-windows`), **Git**, and **CUDA 13.2 or newer** for Windows on ARM (`nvcc`; 13.2 for the
  native FP4/FP8 decode, `-Dnative-fp-decode`), on `PATH`.
- About 30 GB on disk (checkpoint, draft model, build).

```powershell
.\windows\build.ps1                 # TensorFold + patches -> work\tensorfold\native\bin\tensorfold-native.exe
.\windows\fetch.ps1                 # checkpoint (pinned, SHA-256 checked); -Dir to put it elsewhere
.\windows\fetch.ps1 -Drafter        # DFlash2 draft model
.\windows\start.ps1                 # http://127.0.0.1:8888/v1; -Model / -Drafter for other folders
.\windows\stop.ps1
```

- **Memory:** `start.ps1` defaults to 2 streams of 32,768 tokens with fp8 KV, for a 64 GB laptop with ~40 GB for the
  GPU (the display takes some of it). Raise `-Parallel` / `-Context` when `nvidia-smi` shows room.
- **Images** (`--vision`) need `cublasLt64_13.dll` (NVIDIA's CUDA 13 `libcublas` for Windows on ARM, not part of the
  driver) on `PATH`; without it `start.ps1` says so and starts text-only.
- **Not on Windows yet:** WebP images (PNG works; JPEG with `turbojpeg.dll` in `work\tensorfold\native\lib`), and
  structured output unless you build `tfgrammar.dll` with `-Xgrammar <xgrammar v0.2.8 checkout>`.
- **Laptops:** on battery Windows slows the GPU a lot (1.5–2.3× slower rounds measured with another TensorFold engine on
  an N1X); measure plugged in.
- Keep the patches' LF line endings (`.gitattributes` does this for a fresh clone), or `git apply` refuses them.

## KV cache & memory budget

On a 128 GB DGX Spark with the defaults (`CONTEXT=262144`, `PARALLEL=8`, `KV_DTYPE=fp8`, `DRAFTS=1`, `VISION=1`,
`TENSORFOLD_MEMORY_RESERVE_GIB=9`):

- **Weights:** ~19.9 GiB (`17.60 GiB` target + `1.67 GiB` DFlash2 + `0.59 GiB` vision), plus scratch. DFlash2's share holds its layers as
  FP8 copies, the target head as an NVFP4 copy, the selector's codebooks and its scratch.
- **Active KV slots:** **36.7 GiB** (`4.59 GiB` a stream × 8 streams = **2,097,152 active tokens**). That's the `fp8` target KV plus DFlash2's
  fixed 40 MiB ring a stream: 5 layers' bf16 K/V over its 2,048-position window.
- **Prompt cache pool:** whatever is left after a `9.0 GiB` reserve. That's **18.5 GiB** on an otherwise idle Spark, less when other
  containers share the memory.
- **Engine total:** ~59.8 GiB (`model 59.83 GiB` in the log) plus the prompt cache.
- **`DRAFTER=dspark`:** `1.54 GiB` of drafter weights and `5.56 GiB` a stream, because DSpark's global layer keeps a bf16 K/V row for every
  position in the window. That leaves a 16.0 GiB prompt cache.

Every stream reserves its full `CONTEXT` window at startup, unless `SHARED_KV=1` (`KV_DTYPE=bf16`): then a request leases its window's pages
as it needs them and waits when the pool is full, which serves 8 × 262,144 bf16 windows with a 20 GiB prompt cache. For exact serving:
- `KV_DTYPE=bf16` (with, say, `PARALLEL=4`) for bf16 KV caches;
- `TF_INKLING2_ATTN_FP8=0` for bf16 attention projections;
- `TF_INKLING2_PREFILL_TC=0` for bf16 prefill experts;
- `TF_INKLING2_ATTN_FP8_TC=0` for bf16-activation prompt attention projections.

## Configuration

All defaults live in [`scripts/config.sh`](scripts/config.sh). Override them from the environment (`PARALLEL=4 ./start.sh restart`) or from
`.env` (the environment wins):

| Variable | Default | Meaning |
| --- | --- | --- |
| `RERISKED` | `0` | `0`: upstream `Inkling-2-Mini` (auto-fetched); `1`: local `Inkling-2-Mini-Derisked` |
| `MODEL_DIR` | `$HOME/models/hf/Inkling-2-Mini` | checkpoint folder, mounted read-only at `/models/ink` |
| `PARALLEL` | `8` | concurrent request slots (each gets a full `CONTEXT` window) |
| `CONTEXT` | `262144` | prompt + reply window a stream (up to `1048576`) |
| `KV_DTYPE` | `fp8` | target KV cache: `fp8` or `bf16` (exact) |
| `DRAFTS` | `1` | `1`: draft with `DRAFTER`; `0`: `--no-drafts` |
| `DRAFTER` | `dflash2` | `dflash2`: the DFlash2 draft model (`--drafter /models/draft`); `dspark`: the checkpoint's DSpark head (`--drafter /models/ink`); `hybrid`: DFlash2 below 2,048 prompt tokens, DSpark from there (`0060`) |
| `SHARED_KV` | `0` | `1` (with `KV_DTYPE=bf16`): caches on pages leased per request (`0057`, and DSpark's global ring with `0058`), so `PARALLEL` × `CONTEXT` may exceed memory; pass `--prompt-cache-gib` |
| `DRAFTER_DIR` | `$HOME/models/hf/Inkling-2-Mini-DFlash2` | DFlash2 folder (auto-fetched), mounted read-only at `/models/draft` |
| `VISION` | `1` | `1`: Inkling 2 vision tower (`--vision`, ~0.59 GiB, PNG/JPEG/WebP); `0`: text only |
| `VISION_URLS` | `0` | `1`: also fetch http(s) image URLs (`--vision-urls`); `data:` URLs always work |
| `VISION_MAX_IMAGES` / `VISION_IMAGE_TOKENS` | unset | images a request (engine default 4, up to 100) and an image's token budget (default 4,096) |
| `THINKING` / `REASONING_EFFORT` | `1` / unset | thinking toggle and an optional default effort (`none`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max`, or `0`–`0.99`) |
| `TEMPERATURE` / `TOP_P` / `TOP_K` | `1.0` / `1.0` / `0` | default sampling (a request's own values win) |
| `MAX_TOKENS` | `32768` | reply budget when a request sets none |
| `PORT` / `HOST` | `8888` / `0.0.0.0` | API listen address |
| `TENSORFOLD_MEMORY_RESERVE_GIB` | `9` | memory kept free when sizing the KV and prompt-cache pool |
| `TF_INKLING2_COPY_EXTEND` | `0` | `1` adds agreement-gated context copies to lone draft windows |
| `TF_INKLING2_LOAD_THREADS` | `12` | Weight packing threads (1–64). Set `1` for serial packing and the mapped read path |
| `TF_INKLING2_ATTN_FP8` | `1` | FP8 attention projections (`0` for exact bf16) |
| `TF_INKLING2_PREFILL_TC` | `1` | Blackwell native FP4/MXFP8 prefill tensor cores (`0` for exact bf16 MMA) |
| `TF_INKLING2_ATTN_FP8_TC` | `1` | FP8 tensor-core prompt attention projections (`0` for exact bf16 activations; decode stays bf16) |
| `NATIVE_FP_DECODE` | `1` | build with `-Dnative-fp-decode` (sm_121a's native FP4/FP8 decode in the expert kernels; exact) |

### API notes

- **Endpoints:** `/v1/chat/completions`, `/v1/completions`, `/v1/responses`, `/v1/messages` (Messages format), `/v1/models`, `/tokenize`,
  `/detokenize`, `/health`, `/metrics`.
- **Vision:** on by default (`VISION=1`, `--vision`). It takes PNG, JPEG and WebP `image_url` data URLs: 4 images a request by default, up to
  100 with `VISION_MAX_IMAGES`. `VISION_URLS=1` also allows http(s) image URLs. An image that can't be decoded is an HTTP 400.
- **Structured output & tool calling:** `response_format` (`json_schema`, `json_object`), `guided_regex`, `guided_choice`, and `tool_choice`
  (`auto`, `required` or a named function). `TF_TOOL_CALL_GUARD=1` hides well-formed calls to tools the request did not offer, and
  `TF_TOOL_CALL_DEBUG=1` logs rejected envelopes.
- **Dashboard:** pass `--dashboard`. With `TENSORFOLD_API_KEY` set, add `--dashboard-open` so a browser can open `/dashboard` and `/stats`
  without the key.
- **Thinking:** the model reasons before answering even at `reasoning_effort: "none"`, so give replies enough `max_tokens`. Per request,
  `"chat_template_kwargs": {"reasoning_effort": "low"}` adjusts it.
- **Exact serial reference:** `"draft": false` on any request turns drafting off. Drafted replies match `"draft": false` token for token.
- **Admission:** when all `PARALLEL` slots are full, new requests are rejected rather than queued.

## Patches (`patches/0001`–`0064`)

Applied in order onto TensorFold `dc2ca8a1` (PR #4441) by `scripts/prepare.sh`:

| Patches | Summary |
| --- | --- |
| `0001`–`0004` | Drafted verify windows with exact conv rollback and taps; the CUDA DSpark drafter (`mtp.safetensors`); `--kv-cache fp8`; the Inkling 2 reply, reasoning and tool parser (PR #4124) |
| `0005`–`0009` | Kernel speedups, all exact: tiled loop mix, batched DSpark holds, FP8 draft head and layers, a 2-warp NVFP4 expert split, a certified lazy unembedding head, warp top-k, fused sliding prompt attention and multi-row projections |
| `0010`–`0012` | vLLM-compatible `reasoning_effort` and `reasoning` field; bf16 decode attention prefetch (`cp.async`); opt-in FP8 attention projections (`TF_INKLING2_ATTN_FP8=1`) |
| `0013` | Structured output (`response_format`, `guided_*`) and `tool_choice` (`required`, a named function) on CUDA: grammar-masked greedy and sampled draws, vLLM-parity Inkling framing and tool-choice prompts, and `libtfgrammar.so` built from the patched tree with xgrammar v0.2.8's compile cache off |
| `0014` | Exact speedups: 4,096-row prompt passes and a 64-entry CUDA graph cache (`wide_graphs`) for drafted and multi-row verify rounds (`TF_INKLING2_WIDE_GRAPHS=0` for the old path) |
| `0015` | Blackwell native block-scaled tensor-core prefill experts (`sm_121a`, `TF_INKLING2_PREFILL_TC=1`): prompt activations quantized once a layer (38 MiB of scratch), then `kind::mxf4nvf4` (layers 0–19) and `kind::mxf8f6f4` (20–23) run directly over TensorFold's packed weights |
| `0016` | Native CUDA vision encoder (`inkling2_vision`): `Inkling2ImageProcessor` (PNG/JPEG/WebP, EXIF orientation, 8×8 checkerboard alpha, `-1.0` padding to 40×40 tiles), the 23-layer ViT with 2D pairwise axial RoPE, LayerScale and bilinear position embeddings, `vision_kernel<64, 8>` tensor-core attention, the 2×2 spatial merge and GELU projector, and image embeddings spliced into the prompt (`--vision`) |
| `0017` | Server fixes: the reply grammar is freed when a stream fails to start (`lane_stream.zig`); opt-in `TF_TOOL_CALL_GUARD=1` and rejected tool-envelope logs (`TF_TOOL_CALL_DEBUG=1`); `--vision-max-images` up to 100; `--dashboard-open` |
| `0018` | DFlash2 drafter (`mini_dflash.zig`, `inkling2/dflash.cu`): `--drafter` on a DFlash2 folder loads it in place of DSpark. Committed taps go through `fc` and the hidden norm into 5 layers' 2,048-position K/V rings; one pass embeds the pending token and 7 masks and runs the two-tap dynamic convs, non-causal block attention and SwiGLU (layers as FP8 copies); an NVFP4 copy of the target head gives each row's top 16, and a GPU candidate selector walks the path (keyed draws for sampled requests). A stream alone gives the round planner each draft's chance, the selector's probability calibrated by what landed. After TensorFold's GLM-5.3-Flash CUDA DFlash2 and [tonyd2wild](https://github.com/tonyd2wild)'s [Inkling DFlash2 patch](https://github.com/tonyd2wild/Inkling-2-Mini-NVFP4-DGX-Spark) |
| `0019`–`0028` | Decode and prefill speedups: calibrated 64-row `shared_costs` and DFlash2 `hold_costs`; skip expired DFlash2 prompt ingest and unread last-visit prompt rows; batched DFlash2 ingest, FP8 `fc`/`kv`, graphed holds, shared ring attention and two-pass radix top-16 selector; fused activation quantization in TC MoE up epilogue; opt-in FP8 tensor-core prompt attention projections (`TF_INKLING2_ATTN_FP8_TC=1`); async raw fp8 K/V prompt attention staging with native `e4m3x2` dequant and trimmed global `grid.z`; native `e2m1x2`/`e4m3x2` decode expert unpacking; 128×128 exact FP8 prompt projections; fused decode K/V 4-tap conv + prep |
| `0029`–`0030` | Prefill fusions and wider chunks (after [plotarmordev](https://github.com/plotarmordev)'s PR #6 and PR #7): fuse prompt loop `gate_prep` into `tf_ink2_loop_gate_down_rows`, direct 4/6-plane consumer stores from `tf_ck8_128_row_split` (eliminating `m.s.fused` staging and `tf_ink2_split_cols`), and 8,192-row prompt chunks |
| `0031`–`0033` | Decode speculation speedups: calibrated DFlash2 verify widths across all stream counts (`TF_INKLING2_DFLASH2_VCAP`), 64K hot-vocabulary NVFP4 DFlash2 draft head (`TF_INKLING2_DFLASH2_HOTVOCAB`, after knapcio / FR-Spec), and exact Block Verification (Sun et al., ICLR 2025) for sampled DFlash2 drafts (`TF_INKLING2_DFLASH2_BV`) |
| `0034`–`0037` | Prefill attention & loop-gate speedups: in-kernel relative-position bias (`TF_INKLING2_PROMPT_ATTN_V2`), single-read prompt loop gates (`TF_INKLING2_PREFILL_GLUE_V2`), single-accumulator 8-warp FlashAttention-2 prompt attention with MMA bias and fused sink/gate (`TF_INKLING2_PROMPT_ATTN_FA2`), and tensor-core prompt loop gates & router/conv-tap row dots (`TF_INKLING2_LOOP_TC`, `TF_INKLING2_ROWS_TC`) |
| `0038`–`0044` | Full-stack decode & prefill polish: one-launch sampled verify tail (`TF_INKLING2_SAMPLED_TAIL_V2`), reusable BF16 prompt scratch for FP8 global attention (`TF_INKLING2_FA2_KV8_EXPAND`), merged separate-input Q/K/V decode launch (`TF_INKLING2_QKV3`), full-vocabulary Block Verification for `top_k=0` (`TF_INKLING2_DFLASH2_BV_FULL`), lossless 12-bit `bf16x` target LM head (`TF_INKLING2_HEAD_BF16X`, after Andy Shu / pico), rank-ordered prompt MoE activations with 128-pair items (`TF_INKLING2_PROMPT_MOE_V2`), and consistent E2 prompt kernels across all prompt chunk sizes |
| `0045`–`0049` | **v3 (zero quality loss):** native `e4m3x2` widening on `<128`-column FP8 decode tiles (`TF_QMMF_BN64_NAT_E4M3`); re-timed shared verify and DFlash2 hold cost tables (`TF_INKLING2_DFLASH2_PRICING_V2`); 3-stage 48 KiB 128×128 row-scaled FP8 prompt projections unlocking 2 CTAs/SM with 0 spills (`TF_CK8_3STAGE`); uncapped `(256, 1)` loop-gate register budget (`TF_INKLING2_LOOP_TC_R1`); and bit-identical Prompt MoE V3 tiles (`TF_INKLING2_PROMPT_MOE_V3`: async input-scale staging, unified 2-half `cp.async` pipeline, 2 K-steps per barrier, byte-permute FP4 unpack, and fast-path SwiGLU epilogue) |
| `0050` | **v3.5, stray-call rescue** (by professorpalmer, see [docs](docs/patch-0050-stray-call-rescue.md)): on requests that declare no tools, a reply that writes a tool-call block is returned as a fenced code block (or a one-line note when it has no code) instead of glued text. Reader-side only, no tokens change. On by default; `TF_INKLING2_STRAY_CALLS=0` restores the old behaviour. `TF_INKLING2_IMPLICIT_CODE_TOOL=1` (off) adds a generic python tool to such prompts |
| `0051` | Test fix: `kernels_test.zig` builds the `Kernels` fixture with the fields `0005`, `0011`, `0024`, `0028`, `0034`, `0036` and `0039` added, so `zig build test-inkling2-cuda-host` compiles again |
| `0052` | Per-depth draft counters: each reply's `speculative.offered_by_depth` / `accepted_by_depth` and `/metrics` `tensorfold:spec_decode_num_{offered,accepted}_tokens_per_pos_total{position}` |
| `0053` | OpenAI `logprobs` / `top_logprobs` on `/v1/completions` and chat: the first token's row and every verify row from the forward's FP32 logits (a logprob round skips the lazy head and `0038`'s bf16-only head), with `--drafter` too |
| `0054` | DSpark decode kernels, exact: attention keys in up to 32 chunks a call, the vocabulary step finishing each stream on its own lane, a warp a query row |
| `0055` | Opt-in prompt scheduling: `TENSORFOLD_PREFILL_SHORT_ROWS` (the short-prompt threshold, default 512 rows) and `TENSORFOLD_PREFILL_SHORT_BURST` (short prompts a visit) |
| `0056` | DSpark keeps a released stream's context, and stashes released contexts (`TF_INKLING2_DRAFT_STASH_MIB`, default 512), so a prompt resumed from the prompt cache drafts warm (`TF_INKLING2_DRAFT_KEEP=0` for the old path, `TF_INKLING2_RESUME_TRACE=1` logs each resume) |
| `0057` | Shared KV (`TF_INKLING2_SHARED_KV=1`, bf16 KV): the 8 whole-cache visits on 2 MiB VMM pages leased per request from one ledger with the prompt cache, a read-only zero page under unwritten rows, snapshots sharing whole pages; 8 × 262,144 bf16 windows with a 20 GiB prompt cache |
| `0058` | With shared KV, DSpark's global ring on leased pages too (`TF_INKLING2_DRAFT_PAGES=1`), mapped a lease quantum at a time; one drafter stash arena (`mini_stash.zig`) |
| `0059` | DFlash2 keeps a released stream's ring: a prompt resumed from the prompt cache whose new rows do not fill the 2,048-row window attends its kept context instead of drafting cold (`TF_INKLING2_DRAFT_KEEP=0` for the old path) |
| `0060` | Optional combined drafter (`DRAFTER=hybrid`, i.e. `TF_INKLING2_DSPARK_DIR` with a DFlash2 `--drafter`): DFlash2 for prompts below `TF_INKLING2_DFLASH2_MAX_PROMPT` (2,048) tokens, DSpark from there; a resumed prompt follows the drafter that holds its context; DFlash2's chances (with `0031`'s lone hold rule) apply only to a step whose one stream drafts with DFlash2 (lanes `Facts.chances_lone`); DFlash2's sampled windows take `0033`'s block verification; no prompt trim (`0020`), as DSpark reads every prompt row |
| `0061` | Stream Inkling tool-call arguments incrementally and preserve the v3.5 stray-call recovery |
| `0062` | Flat suffix lookup index and opt-in agreement-gated copy extension (`TF_INKLING2_COPY_EXTEND=1`) |
| `0063` | Prefer the returning slot and preserve its reusable tail page when resuming with shared BF16 KV |
| `0064` | Parallel weight packing, pinned upload staging, and direct-I/O read-ahead |

For patches through `0060`, `0058` needs `0056` and `0057`, and `0060` needs `0052` and `0056`–`0059`. Apply `0061`–`0064` on top of that stack in order.


### v3.5 (`0050`): stray-call rescue

v3.5 adds one patch, contributed by **professorpalmer** ([kintsugi-method](https://github.com/professorpalmer/kintsugi-method/)). When a request declares no tools, Inkling 2 Mini sometimes writes its code as a tool-call block, and a client that runs code fences finds nothing to run. `0050` changes only how the finished reply is rendered: the code comes back as a fenced block, so the work is not lost. The model, tokens and speed are unchanged, and requests that declare tools are untouched. It is on by default; `TF_INKLING2_STRAY_CALLS=0` turns it off.

On one GB10, sampled, no tools declared: short agent tasks went from 76% to 95% and from 91% to 99%, and in long sessions 3 of 384 checkpoints passed without the patch against 130 of 384 with it. It fixes the output, not the habit, so most long-session checkpoints still fail.

How it works, the switches, all results and the caveats are in **[docs/patch-0050-stray-call-rescue.md](docs/patch-0050-stray-call-rescue.md)**.

![Patch 0050 with and without](docs/patch-0050-impact.png)

## Tools

`tools/` talks to the running server (`API_URL`, default `http://127.0.0.1:8888`, or `PORT`):

| Script | What it checks |
| --- | --- |
| `tools/exact.py` | greedy replies: drafted, `"draft": false` and concurrent must match token for token |
| `tools/prompt_reuse.py` | multi-turn prompt cache reuse |
| `tools/needle.py` | passphrase retrieval in a ~200k-token haystack |
| `tools/bench_streams.py` | decode at 1 to N concurrent requests and prefill 4k to 128k |
| `tools/client.py` | CLI chat client and shared helpers |

## Repository layout

```
start.sh      set up (first run) and start the server
stop.sh       stop it
scripts/      config.sh, prepare.sh, fetch.sh, banner.sh
patches/      0001–0064 applied onto TensorFold at TF_REF
windows/      native Windows on ARM: build.ps1, fetch.ps1, start.ps1, stop.ps1
patches/      0001–0051 applied onto TensorFold at TF_REF
tools/        verification scripts
CREDITS.md    upstream credits
NOTICE        third-party notices
```

## License

Apache-2.0, see [`LICENSE`](LICENSE). Model weights are not part of this repository: `thinkingmachines/Inkling-2-Mini` is Apache-2.0 with Thinking
Machines' [Model Acceptable Use Policy](https://thinkingmachines.ai/model-acceptable-use-policy/), and `Inkling-2-Mini-Derisked` is subject to
the upstream terms and notices.

**Third-party software in the image.** The image `scripts/prepare.sh` builds is based on NVIDIA's PyTorch container
(`nvcr.io/nvidia/pytorch:26.07-py3`). The NVIDIA software in it is governed by the
[NVIDIA Software License Agreement](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-software-license-agreement/) and the
[Product-Specific Terms for NVIDIA AI Products](https://www.nvidia.com/en-us/agreements/enterprise-software/product-specific-terms-for-ai-products/).
By running the image you accept them. The Apache-2.0 license covers this repository's scripts and patches only. The image also carries the licenses of xgrammar,
libjpeg-turbo and libwebp, which it builds.

## Credits

- **Original in v3 (`0038`–`0041`, `0043`–`0049`):** designed and built by **[MiaAI-Lab](https://github.com/MiaAI-Lab)** for this recipe,
  not borrowed:
  - `0038` a one-launch sampled verify tail;
  - `0039` reusable BF16 prompt scratch for FP8 global attention;
  - `0040` a merged separate-input Q/K/V decode launch;
  - `0041` full-vocabulary Block Verification for `top_k=0` (Block Verification itself is Sun et al.'s algorithm);
  - `0043` rank-ordered prompt MoE activations with 128-pair items, and `0044` consistent E2 prompt kernels at every chunk size;
  - `0045`–`0049` (zero quality loss): native `e4m3x2` widening on narrow FP8 decode tiles, re-timed verify and DFlash2 hold cost tables,
    3-stage 128×128 FP8 prompt projections (2 CTAs/SM, 0 spills), an uncapped loop-gate register budget, and Prompt MoE V3 tiles;
  - the native TensorFold implementations of the ideas borrowed in `0031`–`0037` and `0042` (below), including the fix for TensorFold's
    shared-round backoff found while building `0031`; the exact-law Block Verification unit tests (`mini_bv.zig`); and the zero-quality-loss
    checks (`tools/exact.py` 6/6, token SHA parity).
- **Stray-call rescue (`0050`, v3.5):** designed and built by **professorpalmer** ([kintsugi-method](https://github.com/professorpalmer/kintsugi-method/)); tested and added to the recipe by [MiaAI-Lab](https://github.com/MiaAI-Lab).
- **Recipe & patches (`0001`–`0003`, `0005`–`0028`):** created and built by **[MiaAI-Lab](https://github.com/MiaAI-Lab)** (Mia's AI Lab). That
  includes:
  - CUDA DSpark and DFlash2 drafting, `--kv-cache fp8`, and decode and prefill kernel optimizations;
  - 4,096-row passes, wide verify CUDA graphs, and Blackwell native FP4/MXFP8 prefill tensor cores;
  - structured output and `tool_choice`, and native CUDA `inkling2_vision` image support;
  - full TensorFold serving support for `Inkling-2-Mini-Derisked`, whose upstream
    [deployment kit](https://huggingface.co/Blackfrost-AI/Inkling-2-Mini-Derisked/blob/main/deployment-kit/AGENT_INSTRUCTIONS.md) only targets
    vLLM.

  Benchmarked with [sparkDash](https://github.com/MiaAI-Lab/sparkDash/).
- **Engine:** [TensorFold](https://github.com/ashhart/TensorFold) and `tensorfold-native` by Ash Hart ([ashhart](https://github.com/ashhart))
  and contributors.
- **Inkling 2 Mini on CUDA:**
  - Jürgen Schmied ([jschmied](https://github.com/jschmied), [PR #4441](https://github.com/ashhart/TensorFold/pull/4441),
    [#4640](https://github.com/ashhart/TensorFold/pull/4640));
  - [ajensenwaud](https://github.com/ajensenwaud): the Inkling 2 kernels and the reply parser, patch `0004` (#4124–#4128);
  - [BlivionIaG](https://github.com/BlivionIaG), [sethforprivacy](https://github.com/sethforprivacy), [gilby](https://github.com/gilby) and
    [akol1](https://github.com/akol1).
- **Blackwell prefill & chunking ideas:** [Basalt](https://github.com/jesdga95/basalt) by [jesdga95](https://github.com/jesdga95).
- **Reply-grammar leak fix (`0017`):** SvangenStudios' PR #28.
- **DFlash2 drafter (`0018`):** [tonyd2wild](https://github.com/tonyd2wild)'s independent Inkling 2 Mini DFlash2 patch
  ([Inkling-2-Mini-NVFP4-DGX-Spark](https://github.com/tonyd2wild/Inkling-2-Mini-NVFP4-DGX-Spark), Apache-2.0): the NVFP4 draft-head copy and
  the lone-stream draft chances calibrated by what landed.
- **Prefill loop gate fusion, direct plane stores & 8,192-row chunks (`0029`–`0030`):** [plotarmordev](https://github.com/plotarmordev) (PR #6 and PR #7).
- **Ideas borrowed from [knapcio](https://github.com/knapcio)'s SGLang recipe
  ([Inkling-2-Mini-1x-DGX-Spark](https://github.com/knapcio/Inkling-2-Mini-1x-DGX-Spark), MIT):** its levers are the ideas behind
  `0031`–`0037` and `0042`, rebuilt from scratch in TensorFold's engine:
  - `0031` the DFlash verify-width cap at every stream count;
  - `0032` its 64K hot-vocabulary list (`inkling2-mini-hot-r2.json`, the top 65,536 token IDs, used as data; the idea is FR-Spec, Zhao et al., 2025);
  - `0033` block verification on sampled draft steps (the algorithm is Sun et al., ICLR 2025);
  - `0034` and `0036` in-kernel relative-position bias and 8-warp prompt attention;
  - `0035` and `0037` the prefill glue fusion, sliding-window prologue and loop-bank hoist;
  - `0042` the 12-bit `bf16x` target LM head, in [Andy Shu](https://github.com/blaesus)'s [pico](https://github.com/Picom-code/pico-dgx-ds4) format.
- **Block Verification (`0033`, `0041`):** Sun et al., "Block Verification Accelerates Speculative Decoding" (ICLR 2025).
- **Model & derivative:** [Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) by Thinking Machines;
  `Inkling-2-Mini-Derisked` by Blackfrost.
- **Runtime dependencies:** [xgrammar](https://github.com/mlc-ai/xgrammar) (`libtfgrammar.so`, Apache-2.0),
  [libjpeg-turbo](https://libjpeg-turbo.org) and [libwebp](https://chromium.googlesource.com/webm/libwebp) (BSD-3-Clause),
  [Zig](https://ziglang.org), and NVIDIA CUDA.

Full list in [`CREDITS.md`](CREDITS.md).
