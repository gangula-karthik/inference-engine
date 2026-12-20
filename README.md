# inference-engine

A from-scratch LLM inference engine for Apple Silicon, written in C++17 on [MLX](https://github.com/ml-explore/mlx). It serves [Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini), a 24-layer looped mixture-of-experts model, to many users at once from one MacBook Pro (M4 Max, 48 GB). A CLI chat and an OpenAI-compatible HTTP server share one engine with continuous batching, a KV cache built for unified memory, multi-turn KV reuse, and built-in telemetry with a k6 load generator. Under k6 sweeps run from the Mac and from a remote sandbox, the server handled 12 concurrent users with no failed request.

| Metric | Before | After | Change |
|---|---|---|---|
| Single-user decode | 0.5 tok/s | 42.5 tok/s | 85× |
| Time to first token (TTFT), 4,537-token prompt | 224 s | 7.8 s | 29× |
| TTFT, next turn of a 1.2K-token chat | 2.4 s | 0.18 s | 13× |
| Inter-token latency (ITL) p99 at 4.5K context | 1.9 s | 0.056 s | 34× |
| Decode step, 8 users | 0.205 s one at a time | 0.081 s packed | 2.5× |
| Start-up to first token, warm cache | 12.0 s | 0.9–2.1 s | 6–13× |
| Peak memory, single user | 24.5 GB | 17.2 GB | −30% |

<sub>M4 Max (40-core GPU, 48 GB), AC power, no background load. "After" is the final code; "Before" is the earliest measurement of each metric (see [Development progress](#development-progress)). The 8-user row compares two modes of the final code.</sub>

## Contents

1. [Quick start](#quick-start)
2. [What is an inference engine?](#what-is-an-inference-engine)
3. [Requirements](#requirements)
4. [Architecture](#architecture)
5. [Design](#design)
6. [Implementation](#implementation)
7. [Validation](#validation)
8. [Results against the requirements](#results-against-the-requirements)
9. [Development progress](#development-progress)
10. [Limitations and next steps](#limitations-and-next-steps)
11. [References](#references)

## Quick start

You need an Apple Silicon Mac with at least 32 GB of memory, Xcode command-line tools, CMake 3.24 or newer, and about 17 GB of disk for the checkpoint. The first build downloads and compiles MLX v0.33.0, simdjson, cpp-httplib and doctest.

```bash
# 1. Model: 4-bit MLX quantization of Inkling-2-Mini (16.1 GiB). Needs: pip install -U huggingface_hub
hf download lmstudio-community/Inkling-2-Mini-MLX-4bit --local-dir models/Inkling-2-Mini-MLX-4bit

# 2. Build (Release by default)
cmake -S . -B build
cmake --build build -j

# 3a. Chat in the terminal: /new resets the conversation, /stats shows the last turn's speed, /exit quits
./build/inkling chat

# 3b. Or serve the OpenAI-compatible API
./build/inkling serve --port 8000
curl -N localhost:8000/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Explain KV caching in one sentence."}],"stream":true,"max_tokens":128}'
```

Both modes read the model from `models/Inkling-2-Mini-MLX-4bit` unless `--model DIR` says otherwise.

| Endpoint | Purpose |
|---|---|
| `POST /v1/chat/completions` | Chat completion with `stream`, `max_tokens`, `temperature`, `top_k` and `top_p` |
| `GET /v1/models` | Model list |
| `GET /health` | `loading` until the weights are resident, then `ok`; the port opens about 20 ms after start |
| `GET /metrics` | Prometheus telemetry ([details](#telemetry)) |

| Tool | What it measures |
|---|---|
| `./build/engine_tests` | 126 test cases; the golden-logit tests run when the checkpoint is present |
| `./build/memprobe [MODEL] [STEPS]` | Load time, memory, single-user prefill and decode |
| `./build/batch_probe [MODEL] [BATCH] [STEPS] [PROMPT_LEN]` | Packed vs. one-at-a-time decode: speed and logit drift |
| `./build/parity_probe MODEL IDS CHUNK OUT [SPLIT DECODE]` | Last-position logits for comparison with the reference; checkpoint rollback |
| `python3 scripts/bench_cache.py --port 8000` | Server TTFT and ITL, multi-turn reuse, four concurrent requests |
| `python3 loadgen/run.py --binary build/inkling` | k6 concurrency sweep (`brew install k6`) |
| `.venv/bin/python loadgen/run.py --binary build/inkling --k6-host daytona` | The same sweep with k6 in a Daytona sandbox ([setup](#load-from-another-machine)) |
| `python3 loadgen/plot.py` | Redraws the load-test charts from `loadgen/results*.json` (needs matplotlib) |

## What is an inference engine?

An inference engine is the runtime layer of an LLM. It loads the frozen weights of a trained model and uses them to generate output tokens, as efficiently as the hardware permits.

1. The engine receives a prompt from the user.
2. The tokenizer converts the prompt into token ids.
3. **Prefill** runs one forward pass over all prompt tokens. The pass fills the KV cache with the keys and values of every prompt position, and the logits of the last position select the first output token.
4. **Decode** generates one token at a time. Each step runs a forward pass over only the newest token and reuses the cached keys and values instead of recomputing them. The pass produces a logits vector: one raw score per vocabulary entry.
5. The **sampler** converts the logits into a probability distribution with softmax. Temperature, top-k and top-p filter the distribution in that order, and the sampler picks a token from it.
6. The engine decodes the token id back into text and streams it to the user.

Steps 4–6 repeat until the model emits the end-of-sequence (EOS) token or the output reaches its token limit. On top of that, serving many users means adding a scheduler that batches users into shared steps, a KV cache manager that decides whose cache stays in memory, and telemetry that shows whether latency holds under load.

## Requirements

**Question:** How many users, and what latency must hold?
**Answer:** Many users share one local server. Run up to 8 sequences per engine step, queue the rest, and keep inter-token latency bounded even when another user's prompt prefills in the same step.

**Question:** What hardware, and how much memory can the engine use?
**Answer:** A 48 GB M4 Max with a 40-core GPU, 546 GB/s of memory bandwidth and no CUDA. Metal recommends at most 37.4 GiB of GPU working set, so stay under 36 GiB and never swap.

**Question:** Which model, and in what precision?
**Answer:** Inkling-2-Mini as a 4-bit mixed-quant MLX checkpoint (16.1 GiB). Keep the weights packed in memory: in bf16 they alone would exceed 48 GB.

**Question:** Is the chat multi-turn, and how long is the context?
**Answer:** Multi-turn, with up to 32K tokens per user. Keep each user's KV cache between turns so that a new turn prefills only its new tokens.

**Question:** How do clients connect, and what must we observe?
**Answer:** Through a CLI chat and an OpenAI-compatible API that streams tokens. Export latency, throughput and KV-pool metrics that a load test can read.

**Question:** Which sampling methods are required?
**Answer:** Greedy, temperature, top-k and top-p, set per request.

**Question:** How do we prove the output is correct?
**Answer:** Compare last-position logits with the reference implementation. Require the same top token, and no more error than the reference's own two code paths show against each other.

### Functional requirements

- Load the 4-bit mixed-quant checkpoint (nvfp4, mxfp8 and affine 4-bit) from safetensors with a custom parser, keep it packed in memory, and skip the vision tower.
- Tokenize with a from-scratch byte-level BPE tokenizer and apply the model's chat template.
- Run the full Inkling-2-Mini forward pass: 48 layer visits (layers 6–17 loop three times), sliding-window and global attention with learned sinks, short convolutions, and a 128-expert top-8 mixture of experts (MoE).
- Serve concurrent users from one engine with continuous batching: up to 8 sequences per step, 128-token prefill chunks mixed with decode tokens, and one packed forward pass per step.
- Keep each user's KV cache between turns. Clients send the whole conversation; the engine reuses the cached prefix and rolls back to the last prompt end when the resent reply differs from the generated one.
- Bound KV memory with admission control: a 12 GiB block budget, eviction of the least-recently-used idle session, then preemption of the newest running sequence, and a queue for the rest.
- Sample per request with greedy, temperature, top-k or top-p decoding, and stream tokens until EOS or `max_tokens`.
- Expose the engine through an interactive CLI and an OpenAI-compatible HTTP server with server-sent-event (SSE) streaming.
- Export telemetry at `/metrics`: TTFT, ITL, request-time and step-time histograms, plus queue, session and KV-pool gauges.
- Ship a load generator that sweeps concurrency levels, from this machine or a remote one, and reports client-side and server-side latency per level.

### Non-functional requirements

| Requirement | Target | Derivation |
|---|---|---|
| Memory | ≤ 36 GiB, no swap | Metal's recommended GPU working set on this machine is 37.4 GiB (`recommendedMaxWorkingSetSize`), and 36 GiB leaves slack for macOS. Budget: 15.5 GiB of packed text weights + 12 GiB of KV pool + 8.5 GiB for activations and the allocator cache. |
| KV capacity | 9 users at 32K context | A 32K-token user holds 1.31 GiB of KV ([KV cache](#kv-cache-optimised-for-apple-silicon)), and 12 GiB ÷ 1.31 GiB = 9. |
| Batch size | 8 sequences per step | One user below the 9 that fit, which leaves KV headroom for slab growth and preemption churn. |
| Decode speed | ≥ 25 tok/s per user at 8 users | An 8-user step reads about 13 GB: the shared weights of 48 layer visits (0.9 GB), `lm_head` (0.26 GB), and the experts that 8 tokens touch in each visit, `1 − (1 − 8/128)⁸ ≈ 40%` of 0.57–1.05 GB per layer (11.9 GB). At 546 GB/s that caps decode at 42 steps/s; 25 tok/s is 60% of this roofline. |
| Tail latency | p99 ITL ≤ 250 ms while another user prefills | A step that carries a 128-token chunk delays every decode in it: 128 × 1.6 ms (9.6 GFLOP per token at ~6 TFLOPS) + 24 ms for the 8 decode rows at the bandwidth roofline (13 GB ÷ 546 GB/s) ≈ 229 ms. |
| TTFT | ≤ 1 s for a 512-token turn on an idle server | Four 128-token chunks at ~1.6 ms per token ≈ 0.82 s. |
| Correctness | Same top token as the reference; max \|Δlogit\| within the reference's own spread | The reference's fast and plain paths differ from each other by 0.56–0.95 on the golden prompts (bf16 rounding across 48 visits), so a tighter bound cannot be told apart from the reference's own noise. |
| Batch parity | Same tokens at batch 1 and batch 8 | A user's output should not depend on who else is online. |

## Architecture

![High-level architecture: CLI clients send requests to the input processor (chat template and tokenizer); the engine core (model executor, plus a scheduler with waiting and running queues and a KV cache manager) runs them; the output processor (detokenizer and telemetry) streams text and stats back.](image-1.png)

One engine core serves both front ends. `inkling chat` runs it in-process. `inkling serve` runs it on one worker thread behind cpp-httplib handlers: handlers submit requests and wait on a condition variable for the token events of the next step. The engine itself is single-threaded, so model and cache state are never shared across threads.

### Request lifecycle

![Request lifecycle state diagram: a submitted request enters Waiting; admission moves it to Prefilling; when the prompt finishes it moves to Decoding; EOS or max_tokens moves it to Idle. Preempted requests return from Prefilling or Decoding to Waiting. An Idle session returns to Waiting on the next turn, or is evicted (LRU) to end its life.](request-lifecycle.png)

When request gets submitted the engine finds the idle session whose KV covers the longest prefix of it, rolls that session back to its last prompt end if the resent reply differs, and queues only the uncached tokens. Admission needs a free slot (fewer than 8 requests running), prefill budget and enough KV blocks. When a prompt finishes, the cache records a checkpoint and the first token is sampled. Preemption releases a sequence's KV and requeues it at the front. An idle session keeps its KV until LRU eviction needs the blocks.

### One engine step

![One engine step flowchart: evict LRU idle sessions until the head of the queue fits; plan running sequences first, up to 8, with one shared budget of 128 prefill tokens; check for enough free KV blocks, preempting the newest running sequence and requeuing it at the front if not; admit waiting requests in arrival order while slots, prefill budget and blocks remain; reserve each sequence's blocks; run one packed forward pass for every sequence; per sequence, advance its prefill or sample a token, checkpoint KV at prompt end, and move to Idle on EOS or max_tokens; emit token events and step telemetry.](engine-step.png)

From the running queue, the waiting queue and the free block count, it returns the step's batch, each sequence's prefill chunk, and the sequences to preempt. The engine will then execute the plan. Running sequences always come before new admissions, so a burst of arrivals slows the users who are already decoding but never stops them.

### Source layout

| Path | Responsibility | Key types |
|---|---|---|
| `src/core/` | Model config, process-wide GPU stream | `ModelConfig`, `SharedGpuStream` |
| `src/tokenizer/` | Byte-level BPE, written from scratch | `ITokenizer`, `BpeTokenizer` |
| `src/chat/` | Chat template, including the thinking-effort header | `ChatTemplate` |
| `src/model/` | Safetensors parser, Metal IO loader, dequantization, attention, MoE, forward pass | `Weights`, `IModel`, `InklingModel`, `Attention`, `SparseMoE` |
| `src/cache/` | KV storage and the KV admission budget | `CacheView`, `KVCache`, `BlockPool` |
| `src/runtime/` | Step planning, sessions, step execution | `Engine`, `Scheduler`, `Session`, `Sequence` |
| `src/sampling/` | Greedy and stochastic samplers | `ISampler`, `MakeSampler` |
| `src/server/` | OpenAI API, SSE streaming, Prometheus metrics | `Server`, `OaiApi`, `Metrics` |
| `src/ui/` | Interactive chat | `Repl` |
| `tools/`, `scripts/`, `loadgen/` | Probes, server benchmark, k6 load sweep run locally or from a Daytona sandbox | `memprobe`, `batch_probe`, `parity_probe`, `bench_cache.py`, `run.py`, `daytona_k6.py`, `plot.py` |
| `tests/` | doctest suite: config, weights, forward pass, cache, runtime, tokenizer, sampling, server | 126 test cases |

## Design

### KV Cache Optimised for Apple Silicon

The KV cache design is based on four hardware and model characteristics:

- **Unified memory:** The CPU and GPU share a 48 GiB memory pool, eliminating the need for host-to-device copies. The main costs are therefore GPU-memory operations (concatenation, transposes and buffer growth) and synchronisation between execution steps.
- **MLX attention layout:** MLX's `scaled_dot_product_attention` expects keys and values in `[batch, kv_heads, positions, head_dim]` format. Since MLX does not support paged attention, the cache must provide contiguous, correctly ordered views.
- **Model architecture:** Each token passes through 48 layer visits. Of these, 40 use a 1,024-token sliding window, while 8 use global attention. The global visits occur at layers 5, 11, 17 and 23, with layers 11 and 17 executing three times inside the loop. Although looped layers share weights, they require separate K/V caches for each visit.
- **Attention sinks:** Every attention query also attends to an additional zero-valued key and value row, with a learned attention logit.

#### Cache architecture

Each user session maintains two KV stores, both accounted for by a single memory budget:

![KV cache architecture diagram: an attention visit calls Append(visit, k, v), which returns the history plus a zero sink row. The per-session KV cache holds 40 sliding-window visits (a separate ring per visit, K and V of shape 1 x 8 x 2049 x 128 in bf16, 320 MiB fixed, reserving 160 blocks up front) and 8 global visits (one shared slab, K and V of shape 8 x 8 x (capacity + 1) x 128, growing in 64-token increments, 1 block per 64 tokens). Both are charged to one BlockPool of 6,144 blocks of 2 MiB, 12 GiB total.](kv-cache.png)

#### Key design decisions

| Design choice | Why it works | Previous approach |
|---|---|---|
| **Head-major buffers** `[1, 8, rows, 128]` | Matches MLX's attention layout, allowing history to be accessed directly without transposes or copies. | Stored as `[1, T, 8·128]`, requiring re-slicing and transposing on every attention call. |
| **In-place writes using `slice_update`** | Updates existing buffers directly, reducing each token append to a single row write. | Used `concatenate` per token, causing O(N²) copying and 96 forced `eval()` synchronisations per token. |
| **Double-buffered rings** | Maintains chronological key order. When full, the newest rows are moved to the front in one copy per ~1,024 tokens. | Modulo rings used less memory but scrambled row order, requiring attention-time gathers and changing softmax accumulation order. |
| **Sink row stored in the buffer** | The attention view already includes the zero sink row, avoiding additional concatenation. | Added a zero row to K and V separately on every attention call. |
| **One shared global slab** | All 8 global visits share one allocation. Growing by 64 tokens requires exactly one 2 MiB block, keeping memory accounting accurate. | Geometric growth could allocate up to 4× the required capacity and was not fully charged to the pool, undercounting KV usage by approximately 2×. |
| **Counter-based block pool** | Tracks allocated memory without requiring physical paging or scattered block management. | Used hashed copy-on-write superblocks that were written but never read back. |

#### How the sliding-window ring works

For a window size of 1,024 tokens, each ring maintains 2,048 rows plus one sink row.

```text
Initial write:
[k0, k1, k2, ... k2047 | 0]

After compaction:
[k1025, ... k2047 | 0, 0, ... 0]

Attention view:
Chronological history + zero sink row
```

When the buffer fills, the newest 1,023 keys are moved to the beginning. This preserves chronological ordering while avoiding a gather operation during attention.

#### Memory usage

Each token for one attention visit requires 4 KiB of K and V storage:

`2 × 8 heads × 128 dimensions × 2 bytes = 4 KiB`

| Context | Sliding-window rings | Global slab | Total per user | Users in 12 GiB |
|---|---:|---:|---:|---:|
| 1K | 320 MiB | 32 MiB | 352 MiB | 34 |
| 4K | 320 MiB | 128 MiB | 448 MiB | 27 |
| 32K | 320 MiB | 1 GiB | 1.31 GiB | 9 |

For comparison, a conventional cache storing the full K/V history for all 48 visits requires 192 KiB per token. At 32K context, this amounts to approximately 6 GiB per user, limiting the same 12 GiB pool to just 2 users.

#### Prompt-end checkpoints and cache reuse

Chat clients resend the entire conversation with each new request. However, the model's previous reply may be re-rendered, and the API strips the thinking section. As a result, tokens after the previous prompt often no longer match the cached sequence.

To handle this, the engine records a checkpoint at every prompt boundary, storing:

- Ring positions and compaction counters.
- Global slab length.
- Short-convolution states.

These checkpoints retain array handles rather than copying the underlying data.

When a new request arrives, the engine reuses the longest matching cached prefix. If the mismatch occurs within the previous reply, it restores the prompt-end checkpoint by clearing subsequently written rows and restoring the original lengths.

Ring compaction can invalidate a checkpoint because it changes the position of cached tokens. To prevent this, rings that are close to full are compacted before a checkpoint is recorded. This guarantees that at least 1,025 additional tokens can be processed before a new turn requires a full prefill.

#### Performance results

The cache redesign produced significant improvements:

| Metric | Before | After |
|---|---:|---:|
| Single-user decode speed | 0.96 tok/s | 2.00 tok/s |
| Step time over 64 steps | 0.78–1.58 s | 0.49–0.52 s |
| Server ITL p99 at 4.5K context | 1.91 s | 1.27 s |
| Next-turn startup (1.2K-token chat) | 2.36 s | 0.18 s |

Checkpoint rollback was also verified to be bit-identical, with a maximum logit difference of `0.0`.

Overall, the redesign reduces unnecessary memory operations, keeps KV allocation predictable and improves cache reuse across conversation turns. It more than doubles single-user decoding speed while keeping step execution time stable.


### Design patterns and SOLID

![Class diagram of the engine's main types and interfaces. Server and Repl use Engine, which exposes Submit(prompt, params, session), Poll(request), Step() and Snapshot(). Engine depends on IModel (implemented by InklingModel), ITokenizer (implemented by BpeTokenizer), ISampler through a SamplerFactory (implemented by GreedySampler and StochasticSampler), Scheduler and BlockPool. InklingModel uses CacheView, which exposes Append(visit, k, v), Offset(visit) and ConvState(visit, i) and is implemented by KVCache; KVCache charges BlockPool.](class-diagram.png)

| Principle | Where it shows | What it buys |
|---|---|---|
| Single responsibility | Weight loading is four units: `safetensors.cpp` parses headers, `metal_io_loader.cpp` moves bytes, `dequant.cpp` unpacks formats, `weights.cpp` indexes tensors by name and infers their quantization. `Scheduler` only plans, `Engine` executes, `BlockPool` only counts, `KVCache` only stores. | Each unit is testable alone; the scheduler and engine tests run on fakes in milliseconds. |
| Open/closed | A new sampler implements `ISampler`; a new model implements `IModel`. | The runtime does not change for any of them. |
| Liskov substitution | `FakeModel`, `FakeSampler`, `FakeTokenizer` and `MockCache` replace the real classes in tests. | 126 test cases, most of them without the 16 GB checkpoint. |
| Interface segregation | Attention sees `CacheView` (append, offset, conv state). Checkpoint, rollback and release exist only on `KVCache`, which only the engine uses. | Attention cannot touch the session lifecycle, and a cache mock needs three methods. |
| Dependency inversion | `Engine` depends on `IModel`, `ITokenizer` and a `SamplerFactory`. `main.cpp`, the composition root, is the only file that names the concrete classes. | The model, tokenizer or sampler can change without touching the runtime. |

| Pattern | Where | Why |
|---|---|---|
| Facade + pimpl | `Engine` exposes `Submit`, `Poll` and `Step`; `Engine::Impl` hides the scheduler, sessions and pool | The CLI and the server are thin front ends over one runtime |
| Strategy + factory | `ISampler` with `GreedySampler` and `StochasticSampler`, built by `MakeSampler` and injected as `SamplerFactory`. In the load generator, `LocalK6` and `DaytonaK6` behind one k6-host interface | Per-request sampling; a deterministic `FakeSampler` in tests; the sweep runs unchanged wherever k6 runs |
| Adapter | `OaiApi` maps token events to OpenAI JSON and SSE; `Repl` maps them to the terminal | One engine, two front ends |
| Default method | `IModel::ForwardBatch` defaults to a loop over `Forward` | Test fakes implement one method; `InklingModel` overrides it with packed batching |
| Monitor | The server's worker thread runs `Step()` under one mutex; handlers wait on condition variables for the next step | The engine stays single-threaded with no locks inside it |
| RAII | `KVCache` returns its blocks in its destructor; shard buffers and the worker thread clean up on scope exit | Error and preemption paths cannot leak KV budget |
| Lazy initialization | `Weights::Get()` dequantizes a tensor on first use and keeps the result; `Raw()` hands packed bytes to the fused kernels | Only the few tensors that need bf16 are ever expanded |
| Process-wide instance | `SharedGpuStream()` | MLX command encoders are per thread; one shared stream lets the worker and handler threads build graphs on the same GPU queue |

### Key design decisions

| Decision | Alternatives | Why | Cost |
|---|---|---|---|
| MLX as the tensor runtime | PyTorch MPS, raw Metal, NumPy | Native quantized matmuls (affine, nvfp4, mxfp8), `gather_qmm` for MoE, unified memory, lazy graphs with `compile` | Apple-only; no paged-attention kernel |
| Keep every weight packed | Dequantize to bf16 at load | 3.6× fewer bytes per weight read; 6.4 GB less peak memory; decode 27 → 41 tok/s | Kernels must accept each quantization format |
| MoE through `gather_qmm` with sorted routes | Dequantize and matmul each routed expert | One fused kernel per projection instead of thousands of small ones; decode 2 → 26.5 tok/s | Must copy the reference's route sorting and nvfp4 scale exactly to match it |
| Continuous batching with 128-token prefill chunks | Static batches, whole-prompt prefill | A long prompt cannot freeze other users' decoding for seconds | A step with a chunk still delays everyone in it |
| One packed forward pass per step | One forward pass per sequence | Shared weights are read once per step: 2.5× at 8 users | Different matmul shapes change rounding, so batch parity is not exact |
| Contiguous per-user KV with a counting pool | Paged KV blocks with copy-on-write prefix sharing | No gather per attention visit on a stack without paged attention | Users cannot share a common prefix |
| Whole-conversation prompts with prompt-end checkpoints | Server-side session ids, prefix hashing | Works with stateless OpenAI clients; rollback is bit-exact | Identical prefixes from different users still prefill separately |
| Metal IO loader | mmap with no-copy buffers, `mx::load` | Weights are resident before the first request instead of faulting in during it | More code; mmap stays as a fallback |

## Implementation

### Weight Loading Optimised for Apple Silicon

#### The initial problem

The original loader used `mmap` to map each weight shard and wrapped the tensors in zero-copy Metal buffers. However, this did not actually load the weights into memory. Instead, all 16 GiB were brought in gradually through page faults during the first forward pass. This delayed the first generated token by 12 seconds.

MLX's built-in `mx::load` was not a suitable alternative because `Load::eval_gpu` is not implemented for Metal.

To address this, the engine introduced a custom Metal-based loader.

#### Key improvements

1. **Direct Metal I/O:** A high-priority `MTL::IOCommandQueue` reads weight files directly into MLX-allocated shared buffers using DMA. This ensures weights are resident before the first request. The original mmap loader remains available as a fallback.

2. **Coalesced reads:** Instead of reading each tensor separately, contiguous tensors are grouped into larger reads. This reduces 1,627 individual reads to approximately 18 large reads. Aligned tensors become zero-copy views into the shard buffer, while misaligned tensors are copied into aligned buffers. Reads are limited to 1 GiB chunks because `loadBuffer` fails beyond 2 GiB (`INT_MAX`). The return status must also be checked, as failures can otherwise go unnoticed.

3. **Skip unused weights:** Tensor reads are grouped into contiguous runs, splitting whenever gaps exceed 16 MiB. This avoids loading the unused vision tower, which accounts for 0.64 GB in the final shard.

4. **Bind the HTTP port early:** The server now binds its HTTP port before loading weights. During loading, `/health` reports `loading` and `/v1/*` returns HTTP 503. This allows clients to check server readiness instead of repeatedly retrying a refused connection.

#### Performance comparison

| Metric                      |      mmap | Metal IO (per tensor) | Metal IO (coalesced) |
| --------------------------- | --------: | --------------------: | -------------------: |
| Cold weight load            |    7.49 s |                2.72 s |               2.27 s |
| Warm weight load            |   1.13 s¹ |           1.65–1.95 s |          1.37–1.73 s |
| Warm startup to first token |    12.0 s |                 9.5 s |                7.8 s |
| HTTP port available after   | Full load |                2.66 s |               0.02 s |

¹ The mmap loader does not physically read the weights during loading. The cost is deferred to page faults during the first forward pass.

*Cold loads were measured after evicting the page cache.*

#### Results

The coalesced Metal loader reduces cold weight-loading time to 2.27 seconds for 17.3 GB, achieving approximately 7.6 GB/s, close to sequential SSD throughput.

At this point, storage bandwidth becomes the main bottleneck. Further improvements to the I/O implementation are unlikely to significantly reduce loading time and the only way i feel to speed up is to read fewer bytes.

Coalescing also improved decoding throughput from 0.9 to 1.1 tokens/s. This was attributed to reducing 1,627 small allocations to just four page-aligned allocations.

Overall, the new loader moves weight loading out of the first inference pass, reduces unnecessary reads and makes the server available much earlier.

### Profiling-Driven Optimisations

After restructuring the engine, CPU flame graphs and GPU traces were used to identify the main performance bottlenecks. Each optimisation was tested through paired runs and retained only if generated tokens remained identical or became closer to the reference output.

All measurements below were taken on the same idle machine using the saved binary from each stage (`memprobe`, 23-token prompt and 32 decode steps).

#### Performance improvements

| Optimisation                                                       | Main bottleneck removed                                                                     | Decode speed | Peak memory |
| ------------------------------------------------------------------ | ------------------------------------------------------------------------------------------- | -----------: | ----------: |
| Initial restructured KV cache                                      | Baseline                                                                                    |    2.0 tok/s |     24.5 GB |
| MoE using `gather_qmm`                                             | CPU synchronisation, \~57K small GPU dispatches and repeated expert-weight copies per token |   26.5 tok/s |     24.1 GB |
| Last-row `lm_head`, in-buffer sink and GPU sampling                | Unnecessary prompt-row computation, KV history copies and host-side logit transfer          |   26.4 tok/s |     24.1 GB |
| `mx::compile` on elementwise operations                            | Excessive kernel launches in SwiGLU, message gating and L2 clipping                         |   27.4 tok/s |     24.1 GB |
| Remove unused vision tower                                         | 0.6 GB of unnecessary weights                                                               |   27.4 tok/s |     23.5 GB |
| Packed attention, embedding and `lm_head` using `quantized_matmul` | Repeated bf16 expansion of 4-bit weights, which used 3.6× more memory bandwidth per read    |   41.0 tok/s |     17.2 GB |
| Code cleanup (build layers once)                                   | Reduced redundant setup, with no measurable performance change                              |   42.5 tok/s |     17.2 GB |

- The third optimisation has little impact on short-prompt decoding. Its benefits increase with longer prompts and contexts. Removing the host-side logit transfer was particularly useful, as it previously consumed around 10% of execution time while competing for CPU resources.
- The final code cleanup produced no statistically meaningful improvement. Interleaved runs showed 41.6–43.1 tok/s before cleanup and 41.9–43.6 tok/s afterwards, with identical generated tokens. The difference is within normal run-to-run variation.

#### Batching multiple users

The next optimisation focused on processing multiple sequences together rather than executing each request independently.

Using `tools/batch_probe` with 32 decode steps:

| Users | Sequential execution | Packed execution | Speed-up | Total throughput | Per-user throughput |
| ----- | -------------------: | ---------------: | -------: | ---------------: | ------------------: |
| 4     |         0.099 s/step |     0.050 s/step |     2.0× |         80 tok/s |            20 tok/s |
| 8     |         0.205 s/step |     0.081 s/step |     2.5× |         99 tok/s |            12 tok/s |

A packed step processes all sequences together, running shared operations such as projections, normalisation, MoE and `lm_head` once across the combined batch.

Attention and short convolutions remain sequence-specific because each user maintains independent KV caches and convolution states.

This reduces repeated execution overhead and allows the GPU to process more work per kernel launch.

#### Understanding the remaining bottleneck

A single-user decode step reads approximately 3.0 GB of model weights. This includes the selected 8 of 128 experts across the 48 layer visits, shared layer weights and `lm_head`.

Given the available memory bandwidth, the theoretical throughput ceiling is approximately 180 tok/s. Actual decoding reaches around 24% of this limit.

Interestingly, an 8-user step reads approximately 4.3× more data than a single-user step but takes only 3.2× as long.

This suggests that execution time is not determined by memory bandwidth alone. A significant portion comes from fixed overhead, particularly kernel launches and graph construction across the 48 layer visits.

Batching helps reduce this overhead by processing more sequences within the same operations, improving overall GPU utilisation.

#### End-to-end server performance

The final optimisations were evaluated at the server level using `bench_cache.py` against a fresh `inkling serve` instance.

| Metric                                   | Before KV restructure |  After KV restructure |                  Current |
| ---------------------------------------- | --------------------: | --------------------: | -----------------------: |
| TTFT (310 / 1,151 / 4,537-token prompts) | 18.9 / 57.3 / 224.0 s | 17.2 / 56.5 / 234.3 s | **0.65 / 1.95 / 7.83 s** |
| ITL mean / p99 at 4,537 tokens           |       0.628 / 1.905 s |       0.595 / 1.274 s |      **0.026 / 0.056 s** |
| Next turn of a 1.2K-token chat           |       Full re-prefill |       Full re-prefill | **0.18 s (2.36 s cold)** |
| 4 concurrent requests (wall time)        |               181.3 s |               154.1 s |               **4.37 s** |

The results show that the improvements extend beyond raw decoding speed:

- **Faster prompt processing:** TTFT drops substantially across all prompt lengths.
- **Lower generation latency:** ITL p99 at 4,537 tokens falls from 1.905 s to 0.056 s.
- **Better conversation reuse:** Subsequent turns reuse cached prefixes instead of repeating the entire prefill.
- **Higher concurrency:** Four simultaneous requests complete in 4.37 seconds, compared with 181.3 seconds before the KV restructure.

Overall, profiling helped identify and remove bottlenecks across the entire inference pipeline, from expert routing and memory allocation to kernel execution and batching. The biggest gains came from reducing unnecessary data movement and making better use of GPU operations, rather than simply increasing computational throughput.

### Telemetry

The engine stamps each token event with `produced_at` when it samples the token, and the worker thread times every `Step()`. TTFT and ITL therefore measure generation itself. The first version timed tokens in the HTTP handler; under load, handlers drained several buffered tokens back to back, and ITL p50 read as 0.

```mermaid
flowchart LR
    K["k6, loadgen/chat.js<br/>N virtual users"] -- "POST /v1/chat/completions" --> H["HTTP handlers"]
    H -- "Submit, Poll" --> W["Engine worker thread<br/>Step()"]
    W -- "token events + produced_at" --> H
    W -- "step time" --> M[("Metrics<br/>lock-free atomics")]
    H -- "TTFT, ITL, request time, tokens" --> M
    M -- "GET /metrics" --> R["loadgen/run.py<br/>bucket deltas per level"]
```

| Metric | Type | Meaning |
|---|---|---|
| `inkling_requests_total`, `inkling_requests_failed_total` | Counter | Chat completions handled and failed |
| `inkling_prompt_tokens_total`, `inkling_completion_tokens_total` | Counter | Tokens in and out |
| `inkling_ttft_seconds` | Histogram | Submit to first token |
| `inkling_itl_seconds` | Histogram | Gap between consecutive tokens of one request |
| `inkling_request_seconds` | Histogram | Whole request |
| `inkling_step_seconds`, `inkling_steps_total` | Histogram, counter | One engine step |
| `inkling_queue_waiting`, `inkling_sequences_running`, `inkling_sequences_blocked`, `inkling_sessions` | Gauge | Scheduler state |
| `inkling_kv_blocks_used`, `inkling_kv_blocks_free` | Gauge | KV pool occupancy in 2 MiB blocks |

Histograms use fixed log-spaced buckets from 1 ms to 200 s, so a scraper can compute quantiles for any window from the difference of two scrapes. In the CLI, `/stats` prints the last turn's token count and speed.

### Load testing

The load generator answers two questions: how many concurrent chat users one MacBook can serve, and where their latency goes as more arrive. It has three parts: [`loadgen/chat.js`](loadgen/chat.js), a [k6](https://k6.io) script that plays the users; [`loadgen/run.py`](loadgen/run.py), a driver that sweeps concurrency levels with a fresh server per level; and a k6 host that runs k6 on the Mac or in a remote sandbox.

#### Load generator design

One level of a sweep:

```mermaid
sequenceDiagram
    autonumber
    participant D as run.py
    participant S as inkling serve
    participant K as k6 + chat.js
    D->>S: Start a fresh server on this level's port, poll /health
    D->>S: One short warm-up request
    D->>S: GET /metrics (before)
    D->>K: Run N virtual users for 60 s
    loop Each virtual user, back to back
        K->>S: POST /v1/chat/completions (new conversation, max_tokens 128)
        S-->>K: Whole reply with usage
    end
    K-->>D: Summary JSON with request time, tok/s and failures
    D->>S: GET /metrics (after)
    D->>S: SIGTERM, then a 75 s cool-down
    Note over D: Level quantiles from the histogram deltas
```

**Workload.** Each virtual user plays one chat user:

| Choice | Value | Why |
|---|---|---|
| Arrival model | Closed loop: N virtual users (k6 `constant-vus`), each sending its next request as soon as the last one returns | A chat user waits for the reply before typing again, and the question is how many concurrent users fit, so concurrency is the knob |
| Request | Non-streaming `POST /v1/chat/completions` | k6's built-in HTTP client buffers whole responses, and the engine stamps token times itself, so the client does not need the stream |
| Prompt | A new single-turn conversation per request: seeded prose of 343–511 tokens (430 on average, chat template included), ending with "Summarize the observations above in one short paragraph." | No request can reuse another's KV, each prompt takes 3–4 prefill chunks, and seeding by level, user and iteration makes every run send the same prompts |
| Output | `max_tokens = 128`; every request reached the cap | Every request generates the same number of tokens, so request times compare across levels, and a 60 s level still completes 15–36 requests |
| Pacing | 60 s per level, then a 75 s cool-down | Enough requests for a p95 per level; the cool-down keeps heat from one level from slowing the next |

`--prompt-tokens 300` is a target, not an exact size: the generator adds whole paragraphs until it passes the target in words, and the instruction and the chat template add the rest.

**Measurement.** Each level is measured at both ends:

| Source | Measures | How |
|---|---|---|
| k6, at the client | Request time, per-request tok/s (completion tokens ÷ request time), failures (status not 200, or no `usage`) | Custom k6 metrics, written to a JSON summary by `handleSummary` |
| `/metrics`, in the server | TTFT, ITL and step-time quantiles; requests, failures and tokens; KV blocks and sessions | Scraped before and after the k6 run. The driver subtracts the cumulative bucket counts and interpolates quantiles inside a bucket, as Prometheus's `histogram_quantile` does |
| macOS `footprint` | Server memory | Sampled every 5 s by a shell loop outside `run.py`; each level's peak is stored as `peak_footprint_gib` in the results JSON |

Total throughput is the server's completion-token count for the level divided by the k6 run's wall time. `run.py` prints a table and writes one JSON row per level; server logs and raw k6 summaries go to `loadgen/logs/`.

**Design decisions.**

| Decision | Alternative | Why | Cost |
|---|---|---|---|
| k6 as the client | A Python asyncio client; wrk or vegeta | Scripted scenarios, built-in virtual-user executors, per-request timings and a JSON summary hook, in one static binary that also runs in a sandbox | A JavaScript file in a Python harness; no built-in streaming client |
| Closed-loop virtual users | Open loop at a fixed arrival rate (k6 `constant-arrival-rate`) | Matches chat users who wait for each reply, and gives the throughput at a known concurrency | At most N requests are ever in flight, so the sweep cannot show a queue growing under overload |
| TTFT and ITL from the server's histograms | A streaming client that times each SSE chunk | The engine stamps a token when it samples it, so handler buffering and the network cannot distort the numbers, and they agree across k6 hosts | Does not show the latency a streaming client sees, network included |
| A fresh server per level | One server for the whole sweep | Each level starts with an empty KV pool and no idle sessions left over from the last level | 1–2 s of weight loading per level, from a warm page cache |
| A warm-up request before the first scrape | Dropping the first seconds of each run | The first request after start-up ran about 0.3 s slower in a spot check (one-time set-up); scraping after it leaves that out of the level | One extra request per level |
| Quantiles from histogram deltas | Per-request logs, or windowed statistics inside the server | The server knows nothing about load tests, and any scraper can compute any window from two scrapes | Precision is limited by the bucket edges |
| One port per level | Reusing one port | The remote tunnel forwards every level's port once, at start-up, and a new server never collides with the previous one's socket | A port range: 8930–8934 for five levels |
| A pluggable k6 host | k6 wired to the Mac | `run.py` sees one small interface (`target_host`, `check`, `run`, and a `with` block for set-up and clean-up), so `LocalK6` and `DaytonaK6` are interchangeable | A remote host adds a network round trip to client-side times |

**What the sweep does not cover.**

- **Overload.** Closed-loop users keep at most N requests in flight, so the queue never holds more than N − 8. An arrival-rate scenario would show where the queue starts to grow without bound.
- **Streaming latency at the client.** TTFT as a streaming client sees it, network included.
- **Multi-turn reuse under load.** Every request starts a new conversation; `scripts/bench_cache.py` measures reuse separately.

#### Results on the Mac

```bash
python3 loadgen/run.py --binary build/inkling --levels 1 2 4 8 12 --duration 60s --cooldown 75   # writes loadgen/results.json
python3 loadgen/plot.py                                                                           # redraws the charts
```

![Load sweep on the Mac, 1 to 12 concurrent users, no failed requests. Throughput: total rises from 31 to 61 tok/s while per-request speed falls from 31.8 to 6.0 tok/s. TTFT: p50 from 0.8 to 5.8 s, p95 from 1.8 to 18.6 s. ITL: p50 from 0.035 to 0.08 s; p95 and p99 rise to 0.41 and 0.48 s, above the 0.25 s p99 target from 2 users on. Memory: process footprint from 28 to 35 GiB against the 36 GiB budget; KV in use from 5.3 to 11.9 GiB.](loadgen/plots/concurrency-mac.png)

- **Throughput saturates; nothing fails.** Total throughput climbs from 31 to 61 tok/s between 1 and 12 users while each request slows from 31.8 to 6.0 tok/s. No request failed, even at 12 users, where the 4 users above the 8-sequence cap wait in the queue (TTFT p95 18.6 s).
- **The tail comes from the prefill mix, not decode.** ITL p50 stays at 0.035–0.080 s at every level, which is one token per steady packed step. The tail comes from steps that also carry a 128-token prefill chunk: at 8 users about 10% of token gaps land in the 0.2–0.5 s bucket, because each finished request admits a new prompt of about 430 tokens, which takes three or four chunks. About 18% of steps at 8 users carry a chunk.
- **Idle sessions fill the KV pool by design.** A finished session keeps its KV for a possible next turn until LRU eviction needs the blocks: 2,694 blocks are in use after the 1-user level and 6,092 of 6,144 after the 12-user level.
- **Memory peaks at the budget.** With the KV pool full, the server's footprint reached 35 GiB at 12 users, against the 36 GiB budget. In the last seconds of that level, with a VM and other apps open, macOS swapped out about 1 GB.
- **The telemetry catches machine state.** An earlier sweep, run on battery with Low Power Mode on, was 2–5× slower at every level (6.4 tok/s in total at 1 user instead of 31). The whole step histogram shifted by the same factor, which pointed at the machine rather than the engine ([`loadgen/results-low-power.json`](loadgen/results-low-power.json)).

#### Load from another machine

With `--k6-host daytona`, `run.py` runs k6 in a [Daytona](https://www.daytona.io) sandbox instead of on the Mac. The load crosses a real network, and k6 stops competing with the server for the Mac's CPU. The Mac runs Tailscale with shields up, which blocks inbound connections, so the sandbox cannot connect to the server. Instead, the Mac connects out to the sandbox and forwards the sweep's ports back over that connection:

```text
k6 in the sandbox → 127.0.0.1:<port> → sshd → SSH connection opened by the Mac, over Tailscale → inkling serve on the Mac
```

| Step | What happens | Why |
|---|---|---|
| 1. Create | One sandbox per sweep: Debian slim with k6 v2.4.0, Tailscale and OpenSSH. Its lifecycle policy deletes it when the sweep's time budget runs out | No sandbox outlives the sweep, even if `run.py` is killed |
| 2. Join | `tailscaled` joins the tailnet as an ephemeral node with userspace networking. Under Tailnet Lock, the Mac signs that one node key | No root or TUN device needed; the auth key stays unsigned, so it cannot admit other nodes |
| 3. Tunnel | sshd listens on the sandbox's loopback and accepts one throwaway key; the Mac runs `ssh -R` for the sweep's ports only | The Mac accepts no inbound connections, and the server is never exposed to the internet |
| 4. Run | For each level, a `/health` check through the tunnel, then k6 in the sandbox; the k6 summary is copied back | Same `results.json` format, plus `"k6_host": "daytona"` |
| 5. Clean up | Close the tunnel, `tailscale logout`, delete the sandbox | Nothing is left on the tailnet or in the Daytona account |

```bash
python3 -m venv .venv && .venv/bin/pip install -r loadgen/requirements-remote.txt
export DAYTONA_API_KEY=...   # from the Daytona dashboard
export TS_AUTHKEY=...        # Tailscale admin console → Settings → Keys: ephemeral, pre-approved
.venv/bin/python loadgen/run.py --binary build/inkling --k6-host daytona --levels 1 2 4 8 12 --duration 60s --cooldown 75 \
  --out loadgen/results-daytona.json
```

Both secrets are read from the environment only; the Tailscale key reaches `tailscale up` as an environment variable, never in a command line.

The same sweep from a sandbox in us-east, with the same binary and on AC power:

![The sweep with k6 on the Mac and with k6 in the sandbox. Throughput: the two match within 1.3% at 4 to 12 users; from the sandbox it is 4.5% and 5.7% lower at 1 and 2 users. Request p50, sandbox minus Mac: 0.25 s and 0.29 s longer at 1 and 2 users, within 0.3 s either way at 4 to 12 users. ITL p99: the two match at 8 and 12 users.](loadgen/plots/concurrency-sandbox.png)

- **Running k6 on the Mac did not skew the local sweep.** At 4–12 users, where the server is saturated, total throughput matches the local run within 1.3%. At 8 and 12 users, the server-side ITL and step quantiles also agree within 0.01 s. At 4 users they differ by up to 0.07 s (ITL p95: 0.17 s locally, 0.10 s here), because that p95 falls near the 0.1 s bucket edge, where interpolation turns a small shift in slow gaps into a large change.
- **The network costs one round trip per request.** At 1–2 users, each request takes 0.25–0.29 s longer and total throughput is 5–6% lower. Requests are non-streaming and back to back, so each virtual user waits one round trip to us-east between requests, and the server has nothing else to do. The engine stamps TTFT and ITL itself, so those are unaffected.
- **No failures through the tunnel, and no swapping.** All 129 requests completed. The footprint peaked at 34 GiB, and macOS swapped nothing; the local run swapped about 1 GB at the end of its 12-user level.

## Validation

| Check | Method | Result |
|---|---|---|
| Loader | Decode tokens with the mmap, per-tensor and coalesced loaders | Identical |
| KV restructure | 64 decode steps, plus a 2,604-token greedy run of 40 tokens, before and after | Identical |
| Sliding window in chunked prefill | 2,604-token prompt against the reference (`parity_probe`) | max \|Δlogit\| 1.04 → 0.64 once every query in a chunk saw a full window, as mlx-lm's `RotatingKVCache` provides |
| MoE kernel | One nvfp4 expert projection against the reference's `ScaledQuantizedSwitchLinear` | max diff 0.0; the old dequantize path was off by 0.03 |
| End-to-end logits | 23-token golden prompt and 2,604-token prompt against the reference's fast and plain paths | max \|Δlogit\| 0.57–0.74, mean ≤ 0.13, same top token; the two reference paths differ from each other by 0.56–0.95 |
| Checkpoint rollback | Prefill 2,000 tokens, checkpoint, decode 40, roll back, prefill the rest; compare with the same chunking without the detour | Bit-identical |
| Code cleanup | 64 decode steps with the binaries before and after | Identical tokens |
| Batch parity | `batch_probe`: 8 sequences, 32 steps, both runs fed the same tokens | Not exact: max \|Δlogit\| usually 0.7–2.1, worst 5.6; same top token in 98.4% of sequence-steps |

Batch parity is not exact because packing changes matmul shapes. MLX then picks different kernels (matrix-vector for one row, matrix-matrix for many) that accumulate in a different order, bf16 rounding compounds over 48 layer visits, and a near-tie in expert routing can flip a route. Exact parity would need batch-invariant kernels with a fixed reduction order.

## Results against the requirements

| Requirement | Target | Measured | Status |
|---|---|---|---|
| Memory | ≤ 36 GiB, no swap | Footprint peaked at 34–35 GiB with 12 users and a full KV pool; one of the two sweeps swapped out ~1 GB at that peak, with other apps open | ⚠️ At the limit |
| KV capacity | 9 users at 32K context | 672 of 6,144 blocks per 32K-token user | ✅ Met |
| Decode speed | ≥ 25 tok/s per user at 8 users | 12 tok/s in steady packed decode; 7 tok/s under k6 load with prefill mixed in | ❌ Not met |
| Tail latency | p99 ITL ≤ 250 ms while another user prefills | p99 ≈ 0.47 s at 8 users (p50 0.08 s) | ❌ Not met |
| TTFT | ≤ 1 s for a 512-token turn, idle server | ≈ 0.96 s, interpolated from 0.65 s at 310 tokens and 1.95 s at 1,151 | ✅ Met |
| Correctness | Same top token; max \|Δlogit\| within the reference's spread | Same top token; 0.57–0.74 against the reference's 0.56–0.95 | ✅ Met |
| Batch parity | Same tokens at batch 1 and batch 8 | Same top token in 98.4% of sequence-steps | ❌ Not met |

What the misses have in common:

- **The budget assumed decode is bandwidth-bound; it is dispatch-bound.** Prefill matched its estimate (1.7 ms per token measured, 1.6 ms budgeted). The decode rows of an 8-user step were budgeted at 24 ms from the bandwidth roofline; a packed 8-user step measures 81 ms, because attention and the short convolutions still launch once per sequence in each of the 48 visits. That one gap explains the decode-speed miss and most of the tail-latency miss.
- **A 128-token chunk is too large for a 250 ms step at 8 users.** The chunk alone costs about 0.22 s, and with 8 decode rows the step lands in the 0.2–0.5 s bucket.
- **Memory is bounded for KV but not for MLX's buffer cache.** Admission control caps KV at 12 GiB, but the allocator cache has no limit and the process footprint is not exported, so the budget held with no margin.
- **Batch parity is a property of the kernels, not of the scheduler.**

## Development progress

| Stage | Commits | What changed | Measured effect |
|---|---|---|---|
| 1. Engine from scratch | `cedb61f` | Safetensors parser, BPE tokenizer, chat template, forward pass, scheduler, KV cache, samplers, CLI, OpenAI server | First end-to-end chat |
| 2. 4-bit checkpoint | `11304c2` | nvfp4, mxfp8 and affine dequantization | 16.1 GiB of weights, with room left for KV |
| 3. Weight loading | `be59b0e` `d533096` `eaaa83f` `a01ac2e` | Metal IO loader, coalesced reads, port-first start-up, hardened error paths | Start-up to first token 12.0 → 7.8 s; decode 0.5 → 1.1 tok/s |
| 4. KV cache restructure | `4bd9871` `3280cc2` | Head-major rings and slab, in-place writes, server benchmark harness | Decode 1.0 → 2.0 tok/s with a flat step time |
| 5. Profiling pass | `5f052cf` `fd86fd8` `749b03d` `1cfcac8` `d494e7a` | MoE `gather_qmm`, packed weights, packed batching, `compile`, KV reuse with checkpoints, KV accounting fixes, probes | Decode 2.0 → 41 tok/s; TTFT at 4.5K tokens 234 → 7.8 s |
| 6. Telemetry and load testing | `ac62444` | `/metrics`, engine-side token timestamps, k6 sweep | 12 concurrent users with no failures; the ITL tail traced to prefill chunks |
| 7. Cleanup | this revision | Loader split into units, layers built once, shared helpers, dead code removed | Same tokens, same speed |
| 8. Remote load generator | this revision | `--k6-host daytona`: k6 in a Daytona sandbox, with its traffic tunnelled back over Tailscale | Saturated throughput within 1.3% of the local sweep, so local k6 did not skew it |

## Limitations and next steps

1. **Batched decode attention.** Pad each sequence's KV view to a common length, run one SDPA call with per-row masks, and batch the short-convolution states. This removes the per-sequence dispatches that hold 8-user decode at 12 tok/s per user.
2. **Smaller or adaptive prefill chunks.** Use 64–96 tokens while decoders are waiting and larger chunks when they are not, trading some TTFT for a tail inside 250 ms.
3. **Enforce the memory budget in MLX.** Set `mx::set_memory_limit` to 36 GiB, cap the buffer cache with `mx::set_cache_limit`, and export the process footprint as a `/metrics` gauge.
4. **Finer histogram buckets around 0.25 s,** so tail quantiles are measured instead of interpolated.
5. **Batch-invariant kernels** for exact batch parity.
6. **Cross-user prefix sharing.** This needs a paged-attention Metal kernel that reads shared blocks in place.
7. **Slab growth** briefly holds the old and the new slab (up to 1 GiB at 32K) without charging the pool.
8. **Speculative decoding.** The model's config defines a 3-layer multi-token-prediction (MTP) head, but this 4-bit conversion ships none of its weights. Using it would need those weights, a draft stack, acceptance sampling and KV rollback for rejected drafts; the checkpoint machinery is a start.
9. **A fuller load model.** An open-loop scenario (k6 `constant-arrival-rate`) to find where the queue grows without bound, a streaming client for client-side TTFT, multi-turn virtual users to exercise KV reuse under load, and a mix of prompt lengths.
10. **Out of scope:** image input (the vision tower is not loaded), HTTP hardening (no auth, rate limits, request-size caps or TLS; the server is meant for localhost), and live CLI telemetry beyond `/stats`.

## References

- [MLX](https://github.com/ml-explore/mlx) v0.33.0: tensor runtime, quantized matmuls, `gather_qmm`, `compile`.
- [`internet-projects/inkling2-mlx`](https://github.com/internet-projects/inkling2-mlx): the Python reference implementation used for the parity checks.
- [mlx-lm](https://github.com/ml-explore/mlx-lm): `RotatingKVCache`, whose sliding-window semantics the rings match.
- [`lmstudio-community/Inkling-2-Mini-MLX-4bit`](https://huggingface.co/lmstudio-community/Inkling-2-Mini-MLX-4bit): the checkpoint.
- [vLLM](https://github.com/vllm-project/vllm) and [Efficient Memory Management for LLM Serving with PagedAttention](https://arxiv.org/abs/2309.06180): studied for the scheduler, continuous batching and the block-pool idea; no code taken.
- [cpp-httplib](https://github.com/yhirose/cpp-httplib), [simdjson](https://github.com/simdjson/simdjson), [doctest](https://github.com/doctest/doctest), [k6](https://k6.io).
