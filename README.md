# inference-engine

## Overview

This project explores the design and implementation of a high-performance LLM inference engine on Apple Silicon, focusing on continuous batching, KV cache management, request scheduling, and memory-efficient execution. A k6 load generator in a Daytona sandbox drives concurrent requests to the inference server to measure throughput, latency, and memory usage.

### Contents

- [Overview](#overview)
- [Problem](#problem)
  - [What is an inference engine?](#what-is-an-inference-engine)
- [Solution](#solution)
- [Key Features](#key-features)
  - [CLI and HTTP API](#cli-and-http-api)
- [Architecture](#architecture)
  - [Request lifecycle](#request-lifecycle)
  - [One engine step](#one-engine-step)
  - [Packed model execution](#packed-model-execution)
- [Design Decisions](#design-decisions)
  - [Architecture trade-offs](#architecture-trade-offs)
  - [Design patterns and SOLID](#design-patterns-and-solid)
- [Implementation](#implementation)
  - [Weight Loading Optimised for Apple Silicon](#weight-loading-optimised-for-apple-silicon)
  - [KV Cache Optimised for Apple Silicon](#kv-cache-optimised-for-apple-silicon)
  - [Telemetry](#telemetry)
  - [Load testing design](#load-testing-design)
  - [Source layout](#source-layout)
- [Testing and Validation](#testing-and-validation)
  - [Tests and benchmark commands](#tests-and-benchmark-commands)
- [Performance Results](#performance-results)
  - [Results summary](#results-summary)
  - [Weight-loading benchmarks](#weight-loading-benchmarks)
  - [KV cache performance](#kv-cache-performance)
  - [Profiling-Driven Optimisations](#profiling-driven-optimisations)
  - [Concurrency load sweeps](#concurrency-load-sweeps)
- [Limitations](#limitations)
- [Future Improvements](#future-improvements)
- [Getting Started](#getting-started)
- [References](#references)

## Problem

The target is a 48 GB M4 Max MacBook Pro with a 40-core GPU and 546 GB/s of memory bandwidth. The CPU and GPU share that memory with macOS, and the engine runs GPU operations through Metal. Inkling-2-Mini's bf16 weights alone would exceed the machine's capacity. The engine needs to fit the model, conversation caches and activations in memory while processing new prompts alongside replies already in progress. The engine's 36 GiB memory budget leaves room below Metal's recommended 37.4 GiB working set on this Mac.

### What is an inference engine?

An inference engine is the runtime layer of an LLM. It loads the frozen weights of a trained model and uses them to generate output tokens, as efficiently as the hardware permits.

1. The engine receives a prompt from the user.
2. The tokenizer converts the prompt into token IDs.
3. **Prefill** processes the prompt and stores attention keys and values (KV) for later steps. This engine splits long prompts into chunks and samples the first output token from the logits at the final prompt position.
4. **Decode** generates one token per step for each decoding request. The forward pass processes the newest token and reuses the cached keys and values. It returns one raw score (logit) per vocabulary entry.
5. The **sampler** picks the highest-scoring token in greedy mode. Otherwise, it scales logits by temperature, applies top-k, converts the remaining scores to probabilities with softmax, applies top-p and samples a token.
6. The engine decodes the token ID back into text and streams it to the user.

Sampling and streaming start at the end of prefill. Decode, sampling and streaming then repeat until the model emits an end-of-sequence (EOS) token or reaches the output token limit. On top of that, serving many users means adding a scheduler that batches users into shared steps, a KV cache manager that decides whose cache stays in memory, and telemetry that shows whether latency holds under load.

Each active request has one **sequence** in the scheduler. It tracks the prompt, any tokens reused from cache and the reply tokens generated so far. **TTFT** is time to first token. **ITL** is inter-token latency, the gap between successive output tokens.

## Solution

The engine serves [Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini), a 24-layer looped mixture-of-experts model, from a 16.1 GiB mixed-quantization 4-bit checkpoint. The C++17 runtime implements weight loading, tokenization, the model forward pass, scheduling, KV caching and sampling. It uses [MLX](https://github.com/ml-explore/mlx) for Metal tensor operations and keeps the large weight matrices packed through inference.

Continuous batching lets the engine process new prompts alongside ongoing replies. It reuses the cached conversation prefix across turns and uses a shared KV memory budget to decide which requests can enter a batch.

## Key Features

- **Local chat and serving.** Run an interactive terminal chat or serve an OpenAI-compatible API with token streaming.
- **Continuous batching.** Process new prompts and ongoing replies in the same batch.
- **Multi-turn KV reuse.** Reuse matching conversation prefixes within a shared 12 GiB KV budget sized for nine 32K-token sessions.
- **Per-request sampling.** Choose greedy decoding or configure temperature, top-k and top-p.
- **Telemetry and load testing.** Collect latency, throughput and KV-pool metrics and sweep concurrency with k6 running in a Daytona sandbox.

### CLI and HTTP API

The terminal chat supports multi-turn conversations, `/new` to start over, `/stats` for the last turn's token count and speed, and `/exit` to quit. The HTTP API returns whole completions or streams tokens as server-sent events.

| Endpoint | Purpose |
|---|---|
| `POST /v1/chat/completions` | Chat completion with `stream`, `max_tokens`, `temperature`, `top_k` and `top_p` |
| `GET /v1/models` | Model list |
| `GET /health` | `loading` while the engine initializes, then `ok` when it is ready to serve |
| `GET /metrics` | Prometheus telemetry ([details](#telemetry)) |

## Architecture

![High-level architecture: CLI clients send requests to the input processor (chat template and tokenizer). The engine core (model executor, plus a scheduler with waiting and running queues and a KV cache manager) runs them. The output processor (detokenizer and telemetry) streams text and stats back.](docs/images/architecture.png)

One engine core serves both front ends. `inkling chat` runs it in-process. `inkling serve` runs it on one worker thread behind cpp-httplib handlers: handlers submit requests and wait on a condition variable for the token events of the next step. The worker executes every generation step. A mutex serializes handler access to the engine with worker execution.

### Request lifecycle

![Request lifecycle state diagram: a submitted request enters Waiting. Admission moves it to Prefilling. When the prompt finishes, it moves to Decoding. EOS or max_tokens moves it to Idle. Preempted requests return from Prefilling or Decoding to Waiting. An Idle session returns to Waiting on the next turn, or is evicted (LRU) to end its life.](docs/images/request-lifecycle.png)

For HTTP requests, the engine looks for the idle session with the longest reusable prefix. The CLI supplies a session ID. The engine prefills the uncached suffix when it can reuse a prefix, and processes the full prompt when no cache state matches. Admission needs a free slot (fewer than 8 requests running), prefill budget and enough KV blocks. When a prompt finishes, the cache records a checkpoint and the first token is sampled. Preemption releases a sequence's KV and requeues it at the front. An idle session keeps its KV until LRU eviction needs the blocks.

### One engine step

![One engine step flowchart: evict LRU idle sessions until the head of the queue fits. Plan up to 8 running sequences first, with one shared budget of 128 prefill tokens. If free KV blocks run short, preempt the newest running sequence and requeue it at the front. Admit waiting requests in arrival order while slots, prefill budget and blocks remain. Reserve blocks and run one packed forward pass for the batch. For each sequence, advance prefill or sample a token, checkpoint KV at prompt end, and move to Idle on EOS or max_tokens. Emit token events and step telemetry.](docs/images/engine-step.png)

The scheduler plans running requests first and shares a budget of 128 prefill tokens across the batch. It evicts the least recently used idle sessions as needed for admission. If a running batch still needs more KV blocks, it preempts the newest running request.

### Packed model execution

A packed step processes all sequences together, running shared operations such as projections, normalisation, MoE and `lm_head` once across the combined batch.

Attention and short convolutions remain sequence-specific because each user maintains independent KV caches and convolution states.

## Design Decisions

### Architecture trade-offs

| Decision | Alternatives | Why | Cost |
|---|---|---|---|
| MLX as the tensor runtime | PyTorch MPS, raw Metal, NumPy | Native quantized matmuls (affine, nvfp4, mxfp8), `gather_qmm` for MoE, unified memory, lazy graphs with `compile` | Apple-only and lacks a paged-attention kernel |
| Keep the large weight matrices packed | Dequantize to bf16 at load | About 28% of the bytes per weight read compared with bf16, with lower peak memory and faster single-user decode | Kernels must support each quantization format. Packed and bf16 kernels can round differently, which can lead to small differences in logits. |
| MoE through `gather_qmm` with sorted routes | Dequantize and matmul each routed expert | One fused kernel per projection reduces expert dispatches and copies | Must copy the reference's route sorting and nvfp4 scale exactly to match it |
| Continuous batching with 128-token prefill chunks | Static batches, whole-prompt prefill | Long prompts can make progress between decode steps | A step with a chunk still delays everyone in it |
| One packed forward pass per step | One forward pass per sequence | The batch reuses shared weights and reduces dispatch overhead | Different matmul shapes change rounding, so batch parity is not exact |
| Contiguous per-user KV with a counting pool | Paged KV blocks with copy-on-write prefix sharing | No gather per attention visit on a stack without paged attention | Users cannot share a common prefix |
| Whole-conversation prompts with prompt-end checkpoints | Server-side session ids, prefix hashing | Works with stateless OpenAI clients and supports bit-exact rollback | Identical prefixes from different users still prefill separately |
| Metal IO loader | mmap with no-copy buffers, `mx::load` | Weights are resident before the first request instead of faulting in during it | More code to maintain, including the mmap fallback |

### Design patterns and SOLID

![Class diagram of the engine's main types and interfaces. Server and Repl use Engine, which exposes Submit(prompt, params, session), Poll(request), Step() and Snapshot(). Engine depends on IModel (implemented by InklingModel), ITokenizer (implemented by BpeTokenizer), ISampler through a SamplerFactory (implemented by GreedySampler and StochasticSampler), Scheduler and BlockPool. InklingModel uses CacheView, which exposes Append(visit, k, v), Offset(visit) and ConvState(visit, i) and is implemented by KVCache, which charges BlockPool.](docs/images/class-diagram.png)

| Principle | Where it shows | What it buys |
|---|---|---|
| Single responsibility | Weight loading is four units: `safetensors.cpp` parses headers, `metal_io_loader.cpp` moves bytes, `dequant.cpp` unpacks formats, `weights.cpp` indexes tensors by name and infers their quantization. `Scheduler` only plans, `Engine` executes, `BlockPool` only counts, `KVCache` only stores. | Each unit is testable alone. The scheduler and engine tests run on fakes in milliseconds. |
| Open/closed | A new sampler implements `ISampler` and a new model implements `IModel`. | The runtime does not change for any of them. |
| Liskov substitution | `FakeModel`, `FakeSampler`, `FakeTokenizer` and `MockCache` replace the real classes in tests. | Most tests can run without loading the full checkpoint. |
| Interface segregation | Attention sees `CacheView` (append, offset, conv state). Checkpoint, rollback and release exist only on `KVCache`, which only the engine uses. | Attention cannot touch the session lifecycle, and a cache mock needs three methods. |
| Dependency inversion | `Engine` depends on `IModel`, `ITokenizer` and a `SamplerFactory`. `main.cpp` wires up the production implementations. | The model, tokenizer or sampler can change without touching the runtime. |

| Pattern | Where | Why |
|---|---|---|
| Facade + pimpl | `Engine` exposes `Submit`, `Poll` and `Step`. `Engine::Impl` hides the scheduler, sessions and pool | The CLI and the server are thin front ends over one runtime |
| Strategy + factory | `ISampler` with `GreedySampler` and `StochasticSampler`, built by `MakeSampler` and injected as `SamplerFactory`. In the load generator, `LocalK6` and `DaytonaK6` behind one k6-host interface | Supports per-request sampling, deterministic tests with `FakeSampler` and the same sweep on either k6 host |
| Adapter | `OaiApi` maps token events to OpenAI JSON and SSE. `Repl` maps them to the terminal | One engine, two front ends |
| Default method | `IModel::ForwardBatch` defaults to a loop over `Forward` | Test fakes implement one method. `InklingModel` overrides it with packed batching |
| Monitor | The server's worker thread runs `Step()` under one mutex. Handlers wait on condition variables for the next step | The engine stays single-threaded with no locks inside it |
| RAII | `KVCache` returns its blocks in its destructor. Shard buffers and the worker thread clean up on scope exit | Cache destruction and preemption return reserved KV blocks |
| Lazy initialization | `Weights::Get()` dequantizes a tensor on first use and keeps the result. `Raw()` hands packed bytes to the fused kernels | Only the few tensors that need bf16 are ever expanded |
| Process-wide instance | `SharedGpuStream()` | MLX command encoders are per thread. One shared stream lets the worker and handler threads build graphs on the same GPU queue |

## Implementation

The engine parses safetensors with a custom loader, tokenizes input with its own byte-level BPE tokenizer and applies the model's chat template. The forward pass makes 48 layer visits by visiting layers 6–17 three times each and the other 12 layers once each. Layer indices start at zero. It implements sliding-window and global attention with learned sinks, short convolutions and a mixture of experts that selects eight of 128 experts per token.

### Weight Loading Optimised for Apple Silicon

The original loader used `mmap` to map each weight shard and wrapped the tensors in zero-copy Metal buffers. The first forward pass brought all 16 GiB into memory through page faults.

The engine uses a custom Metal loader because MLX's built-in `mx::load` has no Metal implementation of `Load::eval_gpu`.

#### Key improvements

1. **Direct Metal I/O:** A high-priority `MTL::IOCommandQueue` reads weight files directly into MLX-allocated shared buffers using DMA. On the Metal I/O path, weights are resident before the engine starts serving requests. The original `mmap` loader remains available as a fallback.

2. **Coalesced reads:** Instead of reading each tensor separately, contiguous tensors are grouped into larger reads. This reduces 1,627 individual reads to approximately 18 large reads. Aligned tensors become zero-copy views into the shard buffer, while misaligned tensors are copied into aligned buffers. Reads are limited to 1 GiB chunks because `loadBuffer` rejects reads at or above 2 GiB. The loader checks each command buffer's completion status.

3. **Skip unused weights:** Tensor reads are grouped into contiguous runs, splitting whenever gaps exceed 16 MiB. This avoids loading the unused vision tower, which accounts for 0.64 GB in the final shard.

4. **Bind the HTTP port early:** The server now binds its HTTP port before loading weights. During loading, `/health` reports `loading` and the chat and model-list endpoints return HTTP 503. This allows clients to check server readiness instead of repeatedly retrying a refused connection.

### KV Cache Optimised for Apple Silicon

The KV cache design is based on four hardware and model characteristics:

- **Unified memory:** The CPU and GPU share unified memory, so this path does not need explicit host-to-device copies. The main costs are therefore GPU-memory operations (concatenation, transposes and buffer growth) and synchronisation between execution steps.
- **MLX attention layout:** MLX's `scaled_dot_product_attention` expects keys and values in `[batch, kv_heads, positions, head_dim]` format. Since MLX does not support paged attention, the cache must provide contiguous, correctly ordered views.
- **Model architecture:** Each token passes through 48 layer visits. Of these, 40 use a 1,024-token sliding window, while 8 use global attention. The global visits occur at layers 5, 11, 17 and 23, with layers 11 and 17 executing three times inside the loop. Although looped layers share weights, they require separate K/V caches for each visit.
- **Attention sinks:** Every attention query also attends to an additional zero-valued key and value row, with a learned attention logit.

#### Cache architecture

Each user session maintains two KV stores, both accounted for by a single memory budget:

![KV cache architecture diagram: an attention visit calls Append(visit, k, v), which returns the history plus a zero sink row. The per-session KV cache holds 40 sliding-window visits (a separate ring per visit, K and V of shape 1 x 8 x 2049 x 128 in bf16, 320 MiB fixed, reserving 160 blocks up front) and 8 global visits (one shared slab, K and V of shape 8 x 8 x (capacity + 1) x 128, growing in 64-token increments, 1 block per 64 tokens). Both are charged to one BlockPool of 6,144 blocks of 2 MiB, 12 GiB total.](docs/images/kv-cache.png)

#### Key design decisions

| Design choice | Why it works | Previous approach |
|---|---|---|
| **Head-major buffers** `[1, 8, rows, 128]` | Matches MLX's attention layout, allowing history to be accessed directly without transposes or copies. | Stored as `[1, T, 8·128]`, requiring re-slicing and transposing on every attention call. |
| **In-place writes using `slice_update`** | Updates the target rows without appending by concatenation on every decode step. | Used `concatenate` per token, causing O(N²) copying and 96 forced `eval()` synchronisations per token. |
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

Ring compaction can invalidate a checkpoint because it changes the position of cached tokens. To prevent this, rings that are close to full are compacted before a checkpoint is recorded. This leaves room for at least 1,025 additional tokens before compaction can invalidate the checkpoint. If the full cached prefix still matches, the engine can reuse it even after the checkpoint expires.

### Telemetry

The server collects these metrics in Prometheus format on `/metrics`:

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

Histograms use fixed bucket boundaries from 1 ms to 200 s plus an overflow bucket. A scraper can estimate quantiles between two scrapes by subtracting their cumulative bucket counts. In the CLI, `/stats` prints the last turn's token count and speed.

The engine stamps each token event with `produced_at` when it samples the token, and the worker thread times every `Step()`. TTFT and ITL therefore measure generation itself. The first version timed tokens in the HTTP handler. Under load, handlers drained several buffered tokens back to back, and ITL p50 read as 0.

```mermaid
flowchart LR
    K["Daytona sandbox<br/>k6, loadgen/chat.js"] -- "POST /v1/chat/completions" --> H["HTTP handlers"]
    H -- "Submit, Poll" --> W["Engine worker thread<br/>Step()"]
    W -- "token events + produced_at" --> H
    W -- "step time" --> M[("Metrics<br/>lock-free atomics")]
    H -- "TTFT, ITL, request time, tokens" --> M
    M -- "GET /metrics" --> R["loadgen/run.py<br/>bucket deltas per level"]
```

### Load testing design

The load generator runs k6 in a Daytona sandbox and sends chat requests to the inference server on Apple Silicon. The sandbox handles load generation, leaving the inference host's CPU available for serving requests.

- **[`loadgen/chat.js`](loadgen/chat.js)** simulates users with [k6](https://k6.io). Each virtual user sends chat completions back to back with a new seeded prose prompt per request and records request time, per-request tok/s and failures.
- **[`loadgen/run.py`](loadgen/run.py)** starts a fresh server at each concurrency level, warms it up with one request, starts k6 in the sandbox, then merges the `/metrics` deltas with k6's client-side summary into one JSON row per level.
- **[`loadgen/daytona_k6.py`](loadgen/daytona_k6.py)** provisions the [Daytona](https://www.daytona.io) sandbox and connects k6 to the server through a reverse SSH tunnel over Tailscale.

The sequence diagram follows one concurrency level of a sweep.

```mermaid
sequenceDiagram
    autonumber
    participant D as run.py
    participant S as inkling serve
    participant K as Daytona sandbox (k6 + chat.js)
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
| `tools/`, `scripts/`, `loadgen/` | Probes, server benchmark, k6 load sweep from a Daytona sandbox | `memprobe`, `batch_probe`, `parity_probe`, `bench_cache.py`, `run.py`, `daytona_k6.py`, `plot.py` |
| `tests/` | doctest suite: config, weights, forward pass, cache, runtime, tokenizer, sampling, server | 126 test cases |

## Testing and Validation

| Check | Method | Result |
|---|---|---|
| Loader | Decode tokens with the mmap, per-tensor and coalesced loaders | Identical |
| KV restructure | 64 decode steps, plus a 2,604-token greedy run of 40 tokens, before and after | Identical |
| Sliding window in chunked prefill | 2,604-token prompt against the reference (`parity_probe`) | max \|Δlogit\| 1.04 → 0.64 once every query in a chunk saw a full window, as mlx-lm's `RotatingKVCache` provides |
| MoE kernel | One nvfp4 expert projection against the reference's `ScaledQuantizedSwitchLinear` | Maximum difference was 0.0, compared with 0.03 on the old dequantization path |
| End-to-end logits | 23-token golden prompt and 2,604-token prompt against the reference's fast and plain paths | max \|Δlogit\| 0.57–0.74, mean ≤ 0.13, same top token. The two reference paths differ from each other by 0.56–0.95 |
| Checkpoint rollback | Prefill 2,000 tokens, checkpoint, decode 40, roll back, prefill the rest, then compare with the same chunking without the detour | Bit-identical, max \|Δlogit\| 0.0 |
| Code cleanup | 64 decode steps with the binaries before and after | Identical tokens |
| Batch parity | `batch_probe`: 8 sequences, 32 steps, both runs fed the same tokens | Not exact: max \|Δlogit\| usually 0.7–2.1, worst 5.6. Same top token in 98.4% of sequence-steps |

Batch parity is not exact because packing changes matmul shapes. MLX then picks different kernels (matrix-vector for one row, matrix-matrix for many) that accumulate in a different order, bf16 rounding compounds over 48 layer visits, and a near-tie in expert routing can flip a route. Exact parity would need batch-invariant kernels with a fixed reduction order.

### Tests and benchmark commands

| Tool | What it measures |
|---|---|
| `./build/engine_tests` | 126 test cases. The golden-logit tests run when the checkpoint is present |
| `./build/memprobe [MODEL] [STEPS]` | Load time, memory, single-user prefill and decode |
| `./build/batch_probe [MODEL] [BATCH] [STEPS] [PROMPT_LEN]` | Packed vs. one-at-a-time decode: speed and logit drift |
| `./build/parity_probe MODEL IDS CHUNK OUT [SPLIT DECODE]` | Last-position logits for comparison with the reference and for checkpoint rollback checks |
| `python3 scripts/bench_cache.py --port 8000` | Server TTFT and ITL, multi-turn reuse, four concurrent requests |
| `.venv/bin/python loadgen/run.py --binary build/inkling --k6-host daytona` | k6 concurrency sweep from a [Daytona sandbox](#concurrency-load-sweeps) |
| `python3 loadgen/plot.py` | Redraws the load-test charts from `loadgen/results*.json` (needs matplotlib) |

## Performance Results

On the M4 Max with AC power and no background load, single-user decode rose from 0.5 to 42.5 tok/s (85×), and warm startup to the first token fell from 12.0 to 0.9–2.1 s (6–13×).

### Results summary

| Metric | Result |
|---|---|
| Memory footprint at 12 concurrent users | Peaked at 34 GiB during the Daytona-driven sweep, with no swap usage observed. |
| KV cache capacity at 32K context | 672 of 6,144 blocks per session, which fits nine such caches in the pool. |
| Decode speed at 8 concurrent users | 12 tok/s per user in steady packed decode and 7.3 tok/s per request (median) under Daytona-driven k6 load with prefill mixed in. |
| Inter-token latency at 8 concurrent users | p50 0.08 s and p99 0.47 s under Daytona-driven k6 load. |
| Time to first token for a 512-token prompt | About 0.96 s on an idle server, interpolated from 0.65 s at 310 tokens and 1.95 s at 1,151 tokens. |
| Agreement with the reference implementation | Same top token on the validation prompts. Maximum absolute logit differences were 0.57–0.74, compared with 0.56–0.95 between the two reference paths. |
| Batch parity | The top token agreed in 98.4% of sequence-steps when comparing batch sizes 1 and 8. |

### Weight-loading benchmarks

| Metric                      |      mmap | Metal IO (per tensor) | Metal IO (coalesced) |
| --------------------------- | --------: | --------------------: | -------------------: |
| Cold weight load            |    7.49 s |                2.72 s |               2.27 s |
| Warm weight load            |   1.13 s¹ |           1.65–1.95 s |          1.37–1.73 s |
| Warm startup to first token |    12.0 s |                 9.5 s |                7.8 s |
| HTTP port available after   | Full load |                2.66 s |               0.02 s |

¹ The `mmap` loader measures setup time here. It reads weight pages on demand during the first forward pass.

*Cold loads were measured after evicting the page cache. This comparison isolates the loader changes before the later inference optimisations.*

The coalesced Metal loader reduces cold weight-loading time to 2.27 seconds for 17.3 GB, achieving approximately 7.6 GB/s, close to sequential SSD throughput.

At that point, storage bandwidth dominates. Reading fewer bytes offers more room for improvement than tuning the I/O path further.

Coalescing also improved decoding throughput from 0.9 to 1.1 tokens/s. This was attributed to reducing 1,627 small allocations to just four page-aligned allocations.

### KV cache performance

| Metric | Before | After |
|---|---:|---:|
| Single-user decode speed | 0.96 tok/s | 2.00 tok/s |
| Step time over 64 steps | 0.78–1.58 s | 0.49–0.52 s |
| Server ITL p99 at 4.5K context | 1.91 s | 1.27 s |

### Profiling-Driven Optimisations

After restructuring the engine, CPU flame graphs and GPU traces were used to identify the main performance bottlenecks. Each optimisation was tested through paired runs and retained only if generated tokens remained identical or became closer to the reference output.

The profiling table uses measurements from the same idle machine and the saved binary from each stage (`memprobe`, 23-token prompt and 32 decode steps).

#### Performance improvements

| Optimisation                                                       | Main bottleneck addressed                                                                     | Decode speed | Peak memory |
| ------------------------------------------------------------------ | ------------------------------------------------------------------------------------------- | -----------: | ----------: |
| Initial restructured KV cache                                      | Baseline                                                                                    |    2.0 tok/s |     24.5 GB |
| MoE using `gather_qmm`                                             | CPU synchronisation, \~57K small GPU dispatches and repeated expert-weight copies per token |   26.5 tok/s |     24.1 GB |
| Last-row `lm_head`, in-buffer sink and GPU sampling                | Unnecessary prompt-row computation, KV history copies and host-side logit transfer          |   26.4 tok/s |     24.1 GB |
| `mx::compile` on elementwise operations                            | Excessive kernel launches in SwiGLU, message gating and L2 clipping                         |   27.4 tok/s |     24.1 GB |
| Remove unused vision tower                                         | 0.6 GB of unnecessary weights                                                               |   27.4 tok/s |     23.5 GB |
| Packed attention, embedding and `lm_head` using `quantized_matmul` | Repeated bf16 expansion of 4-bit weights, which used 3.6× more memory bandwidth per read    |   41.0 tok/s |     17.2 GB |
| Code cleanup (build layers once)                                   | Reduced redundant setup, with no measurable performance change                              |   42.5 tok/s |     17.2 GB |

- The last-row `lm_head`, in-buffer sink and GPU sampling changes had little impact on short-prompt decoding. They save more work on longer prompts and contexts. The host-side logit transfer alone previously took about 10% of execution time.
- Interleaved runs before and after the final cleanup overlapped: 41.6–43.1 tok/s before and 41.9–43.6 tok/s afterward, with identical generated tokens.

#### Packed batching throughput

Measured with `./build/batch_probe` over 32 decode steps.

| Users | Sequential execution | Packed execution | Speed-up | Total throughput | Per-user throughput |
| ----- | -------------------: | ---------------: | -------: | ---------------: | ------------------: |
| 4     |         0.099 s/step |     0.050 s/step |     2.0× |         80 tok/s |            20 tok/s |
| 8     |         0.205 s/step |     0.081 s/step |     2.5× |         99 tok/s |            12 tok/s |

#### Understanding the remaining bottleneck

A single-user decode step reads approximately 3.0 GB of model weights. This includes the selected 8 of 128 experts across the 48 layer visits, shared layer weights and `lm_head`.

Given the available memory bandwidth, the theoretical throughput ceiling is approximately 180 tok/s. Actual decoding reaches around 24% of this limit.

An 8-user step reads approximately 4.3× more data than a single-user step but takes only 3.2× as long.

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

### Concurrency load sweeps

k6 ran in a Daytona sandbox in the US East region. The inference server ran on the M4 Max host on AC power. The host initiated a reverse SSH tunnel over Tailscale, and k6 sent requests to the forwarded loopback port inside the sandbox. Server-side TTFT and ITL use engine timestamps and exclude network transit.

To reproduce the sweep, use the virtual environment from [Getting Started](#getting-started), connect the inference host to Tailscale, and set `DAYTONA_API_KEY` and `TS_AUTHKEY` in the environment. The Tailscale key should be ephemeral and pre-approved.

```bash
.venv/bin/python -m pip install -r loadgen/requirements-remote.txt
.venv/bin/python loadgen/run.py --binary build/inkling --k6-host daytona \
  --levels 1 2 4 8 12 --duration 60s --cooldown 75 --out loadgen/results-daytona.json
```

![Daytona k6 sweep at 1, 2, 4, 8 and 12 concurrent users. At 12 users, total throughput reaches 61.8 tok/s, p95 TTFT reaches 17.9 s, p99 ITL reaches 0.48 s, and server memory peaks at 34 GiB.](loadgen/plots/concurrency-daytona.png)

- **Throughput.** Total throughput rose from 29.6 to 61.8 tok/s between 1 and 12 concurrent users. Median per-request throughput fell from 29.9 to 6.1 tok/s. All 129 requests completed.
- **Latency.** At 12 users, p95 TTFT reached 17.9 s and p99 ITL reached 0.48 s. The scheduler admits up to eight sequences per step, so additional requests queue while prefill shares time with ongoing decode.
- **Memory.** Server footprint peaked at 34 GiB with no swap usage observed. At the 12-user level, 5,913 of 6,144 KV blocks were in use.

The [recorded results](loadgen/results-daytona.json) include the server footprint sampled separately during the sweep.

## Limitations

- **Decode speed.** With eight users, one decode step took 81 ms. The 24 ms estimate covers only the time to read about 13 GB at peak memory bandwidth. The GPU also runs attention and short convolutions separately for each request at each of the 48 layer visits.
- **Delays between tokens.** The scheduler can process up to 128 prompt tokens in the same step as ongoing replies. Each reply must wait for the step to finish. With eight users, the estimated median gap between tokens was 77 ms. The estimated 99th percentile was 467 ms.
- **Memory use.** The 12 GiB limit applies to the KV cache. MLX also keeps unused buffers for later use. When the global KV cache grows, the old and new buffers can briefly coexist. At 32K tokens, this can require up to 1 GiB of extra memory per session.
- **Latency estimates.** The server groups all token gaps above 200 ms and up to 500 ms in one histogram bucket. The load test estimates percentiles within this range by interpolation.
- **Output differences.** A change in batch size can change the order of calculations. Small rounding differences can then change which token has the highest score. The [batch test](#testing-and-validation) found the same top token in 98.4% of comparisons.
- **Cache reuse.** A new request can reuse a prefix from an idle session. Two active sessions with the same prefix each store a separate copy of its keys and values.
- **Server access.** The server listens on all IPv4 interfaces. It has no built-in authentication, rate limits or TLS. The intended environment is a trusted network.
- **Input and monitoring.** The engine accepts text only. The CLI shows statistics for the last turn with `/stats`. Live metrics are available through the server's `/metrics` endpoint.

## Future Improvements

1. **Batch attention and short convolutions.** The GPU could process several requests together at each layer. Each request would need a mask to exclude padding from attention. Tests with different context lengths would show whether fewer GPU calls offset the cost of padding.
2. **Adjust the prefill budget.** The scheduler could process 64 or 96 prompt tokens per step while it generates replies. It could use the full 128-token budget at other times. Smaller steps could reduce gaps between tokens but increase the time to the first token for new requests.
3. **Monitor total memory use.** The server could report its memory use through `/metrics` and delay new requests as it approaches 36 GiB. MLX treats `mx::set_memory_limit` as a guideline for its own allocations. A separate setting, `mx::set_cache_limit`, controls how much unused memory MLX keeps.
4. **Reduce output differences across batch sizes.** GPU kernels could add values in the same order for each batch size. The `batch_probe` tool could check whether this improves agreement and measure the effect on decode speed.
5. **Share common prompt prefixes.** Active sessions could share one read-only copy of the keys and values for a common system prompt. One option is a Metal attention kernel that reads shared cache blocks directly. Each session would keep its own reply data.
6. **Test speculative decoding.** The model configuration specifies a three-layer multi-token prediction head. The current 4-bit checkpoint lacks its weights. With those weights, the head could propose several tokens for the main model to check in one pass. The engine would need to verify each proposal and restore the cache to the last accepted token after a rejection.
7. **Expand the load tests.** A k6 test with a fixed request rate (`constant-arrival-rate`) could show when the queue starts to grow. A streaming client could measure time to first token over the network. Multi-turn conversations with different prompt lengths could test cache reuse under load.

## Getting Started

Use an Apple Silicon Mac with macOS 14 or later, an Xcode toolchain with the Metal compiler and macOS 14 SDK or later, and CMake 3.25 or later (required by MLX). Allow about 17.3 GB (16.1 GiB) for the checkpoint, plus space for the build. The measurements in this README use a 48 GB machine. The first build downloads and compiles MLX v0.33.0, simdjson, cpp-httplib and doctest.

```bash
# 1. Install the Hugging Face CLI in a virtual environment and download the model
python3 -m venv .venv
.venv/bin/python -m pip install -U huggingface_hub
.venv/bin/hf download lmstudio-community/Inkling-2-Mini-MLX-4bit --local-dir models/Inkling-2-Mini-MLX-4bit

# 2. Build (Release by default)
cmake -S . -B build
cmake --build build -j

# 3. Start terminal chat
./build/inkling chat
```

To use the HTTP API, start the server and leave it running in one terminal.

```bash
./build/inkling serve --port 8000
```

In a second terminal, send a streaming request.

```bash
curl -N http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Explain KV caching in one sentence."}],"stream":true,"max_tokens":128}'
```

Both modes read the model from `models/Inkling-2-Mini-MLX-4bit` unless `--model DIR` says otherwise.

## References

- [MLX](https://github.com/ml-explore/mlx) v0.33.0: tensor runtime, quantized matmuls, `gather_qmm`, `compile`.
- [`internet-projects/inkling2-mlx`](https://github.com/internet-projects/inkling2-mlx): the Python reference implementation used for the parity checks.
- [mlx-lm](https://github.com/ml-explore/mlx-lm): `RotatingKVCache`, whose sliding-window semantics the rings match.
- [`lmstudio-community/Inkling-2-Mini-MLX-4bit`](https://huggingface.co/lmstudio-community/Inkling-2-Mini-MLX-4bit): the checkpoint.
- [vLLM](https://github.com/vllm-project/vllm) and [Efficient Memory Management for LLM Serving with PagedAttention](https://arxiv.org/abs/2309.06180): references for the scheduler, continuous batching and the block-pool design. The engine uses its own implementation.
- [cpp-httplib](https://github.com/yhirose/cpp-httplib), [simdjson](https://github.com/simdjson/simdjson), [doctest](https://github.com/doctest/doctest), [k6](https://k6.io).
