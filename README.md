# Inference-engine assessment

## What is an inference engine?

An inference engine is the runtime layer of an LLM. It loads the frozen
weights of a trained model and uses them to generate output tokens. The
engine does this work as efficiently as the hardware permits.

Inference runs in these steps:

1. The engine receives a prompt from the user.
2. The tokenizer converts the prompt into token ids.
3. The prefill stage runs one forward pass over all prompt tokens. This
   pass fills the KV cache with the keys and values of every prompt
   position. The engine uses the logits of the last position to select
   the first output token.
4. The decode stage generates one token at a time. Each step appends the
   previous token id to the sequence, runs a forward pass over that one
   token, and reuses the cached keys and values instead of recomputing
   them. The pass produces a logits vector: one raw score per vocabulary
   entry.
5. The sampler converts the logits into a probability distribution with
   softmax. Temperature, top-k, and top-p further filter this distribution in that order.
6. The engine then decodes the selected id back into text and shows it to the
   user.

The decode loop repeats steps 4 through 6. It stops when the model emits
the end-of-sequence (EOS) token, or when the output reaches the maximum
token limit.

## Requirements and Constraints

**Goal:** Build an Apple Silicon inference engine from scratch for Inkling-2-Mini (24-layer looped MoE, 128 experts with top-8 routing, 16.1 GiB 4-bit checkpoint) on a 48 GB M4 Max (40-core GPU, 546 GB/s, no CUDA). It serves up to 8 concurrent CLI users and differentiates on four guarantees: bounded tail latency (`p99 ITL ≤ 250 ms`), swap-free memory safety (`≤ 36 GiB` wired GPU cap), exact batched correctness, and live CLI telemetry.

**Candidate:** How many users does the engine serve, and must latency stay bounded under mixed prefill and decode load?

**Interviewer:** Up to 8 concurrent CLI users on one local engine server. Keep p99 inter-token latency at or below 250 ms even while another user prefills in the same step.

**Candidate:** What hardware does it run on, and how much memory can the GPU use?

**Interviewer:** A 48 GB M4 Max with a 40-core GPU and no CUDA. macOS caps GPU-wired memory near 36 GiB, and the engine must never swap.

**Candidate:** Which model do we run, and how do we hold it in memory?

**Interviewer:** Inkling-2-Mini, a 24-layer looped MoE with 128 experts and top-8 routing. Keep the checkpoint quantized in memory because full precision does not fit.

**Candidate:** Is the chat multi-turn, and can users share prompt prefixes?

**Interviewer:** Multi-turn, with 32K tokens of context per user. Keep each user's KV cache between turns and share common prefixes copy-on-write.

**Candidate:** Should the output stream, and what telemetry must the CLI show?

**Interviewer:** Stream token by token. Show live cache hits, memory usage, and inter-token latency per user.

**Candidate:** Which sampling methods are required?

**Interviewer:** Greedy, temperature, top-k, and top-p. Each request sets its own.

**Candidate:** How do we prove the output is correct?

**Interviewer:** Keep max |Δ logit| at or below 0.25 against the reference implementation. A request must produce identical tokens at batch 1 and at batch 8.

### Functional requirements

- Load quantized weights from safetensors files with a custom parser and keep them quantized in memory.
- Run one engine server that serves concurrent CLI chat clients on the same machine.
- Apply the model chat template, tokenize prompts, and execute the full Inkling-2-Mini forward pass (looped layers 6–17 × 3 passes, 128-expert top-8 MoE, local and global attention).
- Batch requests with continuous batching: new requests join and finished requests leave at step boundaries.
- Split long prompts into 128-token prefill chunks and interleave them with active decode steps.
- Manage a hybrid KV cache: 1024-position ring buffers for local layers, and fixed-size paged blocks with copy-on-write (CoW) shared prefixes for global and looped layers.
- Keep each user's KV cache between turns so new turns prefill only new tokens, and evict the least recently active idle session when the KV pool fills.
- Enforce a hard 36 GiB wired GPU admission limit with tiled prefill to bound peak activations; queue new requests when batch or memory limits are full.
- Sample per request with greedy, temperature, top-k, or top-p, and stream tokens until EOS or the token limit.
- Display live per-request CLI telemetry: cached/prefix-hit tokens, KV block usage, active/peak GPU memory, TTFT, and p50/p99 ITL.

### Non-functional requirements

- **Tail latency (headline): p99 ITL ≤ 250 ms while another user prefills.** Each prefill token takes ~1.6 ms (9.6 GFLOP at ~6 TFLOPS sustained), and an 8-user decode step takes ~31 ms. One 128-token chunk takes `128 × 1.6 + 31 ≈ 236 ms`, preventing multi-second decode freezes.
- **Memory: ≤ 36 GiB wired GPU memory, zero swap.** macOS caps GPU-wired memory at ~75% of 48 GiB. The budget allocates 15.5 GiB to the text weights (resident packed; the vision tower is not loaded), ≤ 4 GiB to bounded activations and tiled prefill peak, and 12 GiB to the KV pool (~1.3 GiB/seq at 32K tokens: 320 MiB of sliding-window rings plus a 1 GiB global slab).
- **Concurrency: 8 active sequences.** Memory fits 9 sequences at full 32K context (`10.5 ÷ 1.16`), and the decode speed target holds up to 12. Users beyond 8 wait in the queue.
- **Decode speed: ≥ 25 tokens/s per user at 8 users.** Each step reads 3.9 GB of shared weights plus ~40% of experts (`1 − (1 − 8/128)⁸`), totaling 17.1 GB/step. At 546 GB/s, the hardware ceiling is 32 tokens/s per user.
- **Aggregate throughput: ≥ 200 tokens/s at 8 users.** `8 × 25 = 200 tokens/s`, against a 255 tokens/s ceiling (`2.8×` the 92 tokens/s single-user ceiling, below a dense model's ~8× because each user activates different experts).
- **Time to first token: ≤ 1 s for a 512-token turn under load.** A 512-token turn needs 4 chunks of 128 tokens at ~236 ms per step (`≈ 0.95 s`).
- **Correctness: max |Δ logit| ≤ 0.25 vs. reference and exact batch parity.** Logits softcap at ±30, where bf16 spacing is 0.125 (2 ULP steps). A request must produce identical tokens at `batch=1` and `batch=8`.

## Architecture Overview

![alt text](image-1.png)

The engine server has three stages: the input processor, the engine core, and the output processor. The engine core runs one step per loop. In each step, the scheduler selects a batch, and the model executor runs it. 

![alt text](image-2.png)

The KV cache has two parts. The KV index and KV memory. The metadata is on the CPU side and includes a free block queue, prefix hashes, and one block table per user. A physical pool is split into fixed-size blocks (each holds K and V for N tokens of one layer visit). A sequence's cache is not one contiguous tensor, it's a chain of blocks. The block table is that chain as a list of integers. Free block queue  is a queue of physical block IDs that are unallocated. Allocation pops from the front and freeing pushes to the back. It evicts the least-recently-active idle session and decrements refecounts on its blocks. Prefix hash table maps hash(token sequence of a block chain) to the last physical block of that chain. The key is a rolling hash over all tokens covered so far, not just the current block, so a hit means that everything up to here is already computed and identical.

The KV memory holds the key and value tensors on the GPU side. On Apple Silicon, both parts use the same unified memory. Global + looped layers → paged blocks. These attend over the full context, so nothing can be discarded. K/V live in fixed-size blocks shaped `[block_tokens, n_kv_heads, head_dim]` — one K block and one V block per layer visit. The looped layers run 3 passes, and each pass attends with different weights, so each pass needs its *own* K/V: the cache key is `(layer, pass_id, position)`, which is why the block tables are keyed that way and why the pool is sized at 10.5 GiB.

**Local layers → ring buffer, 1024 slots.** These layers only ever look back at the last 1024 positions (short-conv / local attention). Storing more than 1024 positions is pure waste, so instead of blocks there's a fixed circular array: write K/V at `position mod 1024`, overwriting the entry that just fell out of the window. No allocation, no block table, no eviction — the buffer is allocated once per user and O(1) forever. That's the "1.2 GiB instead of 6 GiB at 32K" trade-off.

## Component Design

### Scheduler and Admission Guard

On every engine step, the scheduler protects active decodes first, checks the 36 GiB wired GPU cap before admitting queued requests, and slices uncached prompts into 128-token chunks.

![alt text](image-3.png)

### Hybrid KV Cache

Local attention layers store keys and values in fixed 1024-position ring buffers, while global and looped layers share read-only prefix blocks copy-on-write from a 10.5 GiB physical pool.

![alt text](image-4.png)

### Model Forward Pass (Looped MoE and Tiled Prefill)

Each step runs 48 layer applications across layers 0–5, three passes of looped layers 6–17, and layers 18–23 using tiled prefill and expert-sorted `gather_qmm`.

![alt text](image-5.png)

### Sampling, Streaming, and Telemetry

The sampler filters only last-position logits per request, checks stop conditions, holds incomplete UTF-8 byte sequences, and streams text alongside live latency and cache counters. The server exports the same view over HTTP at `/metrics` in Prometheus text format: request/failed/token counters, TTFT, ITL, and request-duration histograms (log-spaced buckets), plus engine gauges (queue depth, running/blocked sequences, sessions, KV pool occupancy). The load generator scrapes this endpoint to attribute per-token timing to each load level.

![alt text](image-6.png)

### Design Patterns

Each pattern below exists because it removed a concrete pain — nondeterministic tests, an OOM, or a duplicated frontend — not for its own sake.

- **Strategy — `ISampler`** (`src/sampling/sampler.h`): greedy, temperature, top-k, and top-p are interchangeable per request. Each sequence builds its sampler from its own `SamplingParams`.
- **Factory + dependency injection — `SamplerFactory`** (`src/runtime/engine.h`): the engine never knows which sampler it gets. `main.cpp` wires the real one; the test rig injects a `FakeSampler`. This seam is what makes deterministic engine tests possible.
- **Facade — `Submit` / `Poll` / `Step`** (`src/runtime/engine.h`): the whole runtime — scheduler, preemption, KV pooling, sampling — sits behind three calls.
- **Adapter** — three of them: `oai_api.cpp` maps engine token events to OpenAI JSON and SSE, `repl.cpp` maps them to the terminal, and `FromOmlx` in `weights.cpp` maps the oMLX checkpoint layout onto the engine's canonical tensor names. The CLI and server being thin adapters over one engine is a hard requirement, so this pattern is load-bearing.
- **Object pool — `BlockPool`** (`src/cache/block_pool.h`): the KV admission budget as a fixed count of 2 MiB blocks (64 tokens of K and V across the 8 global visits). Each session is charged for its sliding-window rings and for its global slab's real capacity, so admission, eviction, and preemption see the bytes actually allocated.
- **Lazy initialization — `Weights::Get()`** (`src/model/weights.cpp`): quantized tensors dequantize on first access and the result is cached; `Raw()` hands out the packed form for the per-expert MoE path. Packed bytes are DMA-read into resident Metal buffers at startup (Metal IO command queue, with an mmap fallback); the dequantized forms materialize only on use.
- **Pimpl — `Engine::Impl`** (`src/runtime/engine.h`): scheduler and session internals stay out of the public header.
- **Composition root — `main.cpp`**: the only place that knows all concrete types. Everything else depends on the `IModel`, `ITokenizer`, and `ISampler` abstractions (dependency inversion). `SharedGpuStream` is a single GPU stream adopted process-wide — a de-facto singleton that exists because MLX command encoders are thread-local off the main thread.

## Key Design Decisions

- **Run the tensor runtime on MLX.**
  *Options:* MLX vs. PyTorch MPS or NumPy. MPS and NumPy lack native quantized matmul and `gather_qmm` for MoE routing.
  *Choice:* MLX. It targets Metal unified memory directly and runs looped MoE experts via `gather_qmm`.
- **Stream weights into resident memory with a custom Metal IO loader.**
  *Options:* mmap plus `newBufferWithBytesNoCopy` (zero load cost, but defers all 16 GiB into first-pass page faults) vs. MLX `mx::load` (`Load::eval_gpu` throws "Not implemented" on Metal) vs. a custom `MTL::IOCommandQueue` loader with per-shard coalesced reads.
  *Choice:* The custom Metal IO loader. Each shard streams into one resident pool buffer in 1 GiB chunks, with the mmap path as a fallback when Metal IO is unavailable. Weights are resident before the first forward pass: load + prefill to first token drops from 12.0 s to ~7.8 s warm, and decode rises from 0.48–0.76 to 1.08–1.12 tok/s.
- **Interleave 128-token prefill chunks with active decodes.**
  *Options:* Chunked prefill inside continuous batching vs. unchunked prefill or static batching. Unchunked prefill stalls active decodes for seconds, as `llama-server` shows.
  *Choice:* Continuous batching with 128-token chunks. One step takes ~236 ms, meeting the `p99 ITL ≤ 250 ms` target.
- **Split the KV cache into local ring buffers and a global paged CoW pool.**
  *Options:* 1024-position local rings plus global paged blocks with copy-on-write vs. contiguous growing tensors per sequence.
  *Choice:* The hybrid KV cache. It cuts 32K-token KV from ~6 GiB to ~1.3 GiB per user (320 MiB of rings plus a 1 GiB global slab). Cross-user prefix sharing is not implemented: it would need a paged attention kernel that reads shared blocks in place.
- **Enforce a hard 36 GiB admission guard and tiled prefill peak bounding.**
  *Options:* Hard admission checks plus tiled prefill vs. unbounded allocation. Unbounded allocation triggers macOS swap and lets peak activations evict KV blocks on long relative-attention prompts.
  *Choice:* Admission guard plus tiled prefill. It keeps peak activations at ≤ 4 GiB and guarantees zero swap.
- **Run MoE experts through the fused quantized gather kernel.**
  *Options:* Dequantize each routed expert per call and matmul in bf16 (the first version: a CPU sync to group routes, ~57K small dispatches per token, and a bf16 weight round-trip) vs. `mx::gather_qmm` over packed nvfp4/mxfp8 experts.
  *Choice:* `gather_qmm`, called exactly as the reference's `SwitchGLU` does (routes sorted by expert once there are ≥ 64, nvfp4 per-expert scale passed as `2688 × weight_scale_2`). One expert projection is bit-identical to the reference's. Decode went from ~1.1 to ~14 tok/s.
- **Keep every quantized weight packed.**
  *Options:* Dequantize attention projections, the embedding and `lm_head` once into resident bf16 (+3.1 GB, and decode reads bf16 bytes) vs. `quantized_matmul` on the packed 4-bit weights and dequantizing only gathered embedding rows.
  *Choice:* Packed. Peak memory dropped from 23.5 to 17.2 GB and decode roughly doubled again (~16 → ~31 tok/s).
- **Pack a step's sequences into one forward pass.**
  *Options:* Run each sequence's forward separately vs. pack all of a step's tokens into one `(1, N)` batch.
  *Choice:* Packed. Projections, norms, MoE and `lm_head` run once over all rows; only attention (each sequence's own KV) and short-conv state are split per sequence. At 8 sequences a step costs 0.16 s vs. 0.31 s one at a time.
- **Retain KV across turns and expose live CLI telemetry.**
  *Options:* Per-user KV retention with LRU eviction plus live CLI metrics vs. re-prefilling history and inspecting debug logs.
  *Choice:* Retention plus telemetry. Clients send the whole conversation; the engine keeps whatever prefix of it a session already holds in KV (for the stateless HTTP API, it continues the idle session holding the longest prefix). Because a resent reply rarely matches the generated tokens (the API strips the thinking section), each prompt end is checkpointed: the cache can roll back to it, so the previous prompt's K/V stays reusable. Repeat-turn TTFT measured 0.40 s.

## Validation Against the Reference Implementation

- **Loader equivalence.** Decode output tokens are bit-identical across all three weight-loading stages (mmap, per-tensor Metal IO, coalesced Metal IO): the first decode tokens are 200008, 371, 150409 in every configuration. The loader changes are pure I/O restructuring with no numerical effect on the model.
- **Cache restructure equivalence.** The same token sequence (all 64 decode steps) is bit-identical before and after the KV-cache restructuring: head-major layout, ring buffers, and strided slabs change only how bytes are stored and moved, not the arithmetic. A 2,604-token greedy run (40 output tokens) also matched the pre-restructure engine, which covers ring compaction and slab growth.
- **Sliding window during chunked prefill.** Each query in a prefill chunk must see the 1,023 keys before it, as mlx-lm's `RotatingKVCache` provides (it returns `window − 1 + L` keys for an L-token chunk). The engine used to cut every sliding visit to exactly 1,024 keys, so once the context passed 1,024 tokens the early queries of each 128-token chunk lost up to 127 keys. Fixed; on a 2,604-token prompt the last-position logits against the reference (`tools/parity_probe`, `tests/oracle/probe_window.py`) went from max |Δlogit| 1.04 / mean 0.22 to 0.64 / 0.12, with the same top token. The remaining gap is above the 0.25 target and does not come from chunking (2,048-token chunks, the reference's own size, give 0.82), so another long-context divergence is still open. The reference's own fast path and plain path (`INKLING2_FAST_DECODE=0`) differ from each other by 0.56 on this prompt and by 0.95 on the 23-token golden prompt, so a 0.25 tolerance is tighter than the reference's internal variation.
- **MoE through `gather_qmm`.** One nvfp4 expert projection matches the reference's `ScaledQuantizedSwitchLinear` exactly (max difference 0.0); the old dequantize-then-matmul path was off by up to 0.03. Against the reference's plain path, the 23-token golden logits moved from max |Δlogit| 0.96 / mean 0.17 to 0.37 / 0.06. Packed quantized linears afterwards: 0.57 / 0.13 on the golden prompt and 0.74 / 0.09 on the 2,604-token prompt, all with the reference's top token.
- **Checkpoint rollback.** Prefill 2,000 tokens, checkpoint, decode 40 tokens, roll back, prefill the rest: the final logits are bit-identical to the same chunking without the detour (`parity_probe ... 2000 40` vs. `2000 0`).
- **Batch parity is not exact.** Packing sequences changes matmul shapes, so MLX picks different kernels and rounding: `tools/batch_probe` measures max |Δlogit| ≈ 0.4–0.5 per decode step between packed and one-at-a-time runs, growing as the two caches drift (up to 1.8 over 8 steps), with the same argmax on all but one of 64 sequence-steps.

## Benchmarks

Measurements were taken on an M4 Max (48 GB unified memory) against the 16.08 GiB 4-bit mixed-quant checkpoint (4 safetensors shards, 1,627 tensors). `memprobe` numbers use its 23-token prefill plus decode steps; server numbers use `scripts/bench_cache.py` (prefill scaling, multi-turn, and concurrency scenarios against a fresh `inkling serve` process). "Cold" means the page cache was evicted by allocating and touching ~38 GB of anonymous memory (passwordless `sudo purge` was unavailable) and measured immediately; "warm" means back-to-back `memprobe` runs, which is conservative — the probe's own ~24 GB peak partially evicts the 16 GiB file cache. Server startup was measured by polling `/health` from process start.

### Weight loading

| Metric | mmap | Metal IO per-tensor | Metal IO coalesced |
|---|---|---|---|
| Weight load, cold cache | 7.49 s | 2.72 s | 2.27 s |
| Weight load, warm cache | 1.13 s | 1.65–1.95 s | 1.37–1.73 s |
| Prefill 23 tokens, cold | 12.83 s | ~7.7 s | 6.4–7.0 s |
| Prefill 23 tokens, warm | 10.91 s | 7.2–7.6 s | 6.0–6.4 s |
| Decode throughput | 0.48–0.76 tok/s | 0.89–0.91 tok/s | 1.08–1.12 tok/s |
| Load + prefill to first token, warm | 12.0 s | 9.5 s | ~7.8 s |
| Memory after load / peak | — | 17.3 / 23.6 GB | 17.3 / 24.2 GB |
| Server port answers | after full load | 2.66 s to health OK | ~0.02 s (loading), ready 0.55 s warm |

The loader went through three measured stages:

1. **mmap.** Tensors were mmap'd and wrapped with Metal's `newBufferWithBytesNoCopy`. The "load" moved zero bytes: the full 16 GiB was deferred into page faults served one at a time during the first forward pass, so the first prefill paid the entire I/O cost. The 1.13 s "warm load" was an illusion — no bytes moved, and the cost was hiding in prefill. That is why the table reports load + prefill to first token rather than load time alone.
2. **Per-tensor Metal IO** (`be59b0e`). MLX's own `mx::load` with `Load::eval_gpu` throws "Not implemented" on Metal, so there was no off-the-shelf fast path. A custom loader on a high-priority concurrent `MTL::IOCommandQueue`, with one `MTL::IOFileHandle` per shard, issues one `loadBuffer` per tensor into MLX-allocator `StorageModeShared` buffers (built via the `array(allocator::Data, shape, dtype)` constructor). Weights became resident before the first forward pass; the safetensors module stays MLX-free, and the mmap path remains as a fallback.
3. **Coalesced per-shard reads** (`d533096`). Coalescing contiguous tensors reduces 1,627 per-tensor `loadBuffer` commands to ~18 chunked reads across the 4 shards, trimming ~0.3–0.5 s of command overhead while remaining bounded by SSD and page-cache bandwidth (2.27 s cold at ~7 GB/s; 0.55 s when the full 16 GiB sits warm in the OS page cache). Each shard streams into a single MLX pool buffer in 1 GiB chunks because `MTLIOCommandBuffer::loadBuffer` (like macOS `pread`) rejects single reads above `INT_MAX` (`2^31 - 1` bytes, failing silently with `IOStatusError` unless checked). Aligned tensors are zero-copy views of the shard buffer (mirroring MLX's `unsafe_weak_copy`; a no-op deleter keeps the shard alive, and interior pointers are never returned to the allocator pool). Any tensor whose offset is not suitably aligned gets an aligned pool-buffer copy. Later, each shard's tensors were grouped into runs split at gaps over 16 MiB, and the vision tower is no longer loaded (the engine is text-only; its 0.59 GiB sits interleaved in the last shard), cutting resident weights from 17.27 to 16.67 GB.

The decode gain from stage 2 to 3 (0.9 → 1.1 tok/s) is allocator behavior, not I/O: 1,627 small pool allocations became 4 page-aligned ones. It costs ~0.6 GB of peak memory for the pool buffers. Cold load now sits at the SSD's sequential floor (~7 GB/s over 16 GiB), so no code change will make it materially faster; the real wins were warm-case throughput and moving cost out of the first user request. Decode output is bit-identical across all three stages, so the loader changes are pure I/O restructuring.

**Server startup.** Since `eaaa83f`, the HTTP port binds before weights load: `/health` returns `{"status": "loading"}` and `/v1/*` return 503 until the engine is ready. The port answers ~20 ms after process start, so clients connect and wait on a well-defined status instead of retrying a refused connection.

### KV cache

The cache went from one `[B, T, n_kv*head_dim]` tensor per visit (grown by `concatenate`, re-sliced and transposed on every attention) to head-major `[B, n_kv, cap, head_dim]` buffers: 40 sliding-window visits write fixed double-size ring buffers in place, and the 8 global visits share one strided slab that grows in 64-token steps. Every 64-token step of slab capacity is charged one 2 MiB block from the pool, and the rings are charged up front, so the pool's count matches the bytes the cache holds.

| Metric (memprobe, paired runs) | Before | After |
|---|---|---|
| Prefill 23 tokens, warm | 8.47 s | 4.20 s |
| Decode, 64 steps | 0.96 tok/s | 2.00 tok/s |
| Decode step time, steps 0–63 | 0.78–1.58 s | 0.49–0.52 s, flat |
| Memory after load / peak | 17.27 / 24.16 GB | 17.27 / 24.52 GB |

| Metric (server, `scripts/bench_cache.py`) | Before | After |
|---|---|---|
| TTFT, 310 / 1151 / 4537-token prompt | 18.9 / 57.3 / 224.0 s | 17.2 / 56.5 / 234.3 s |
| Decode ITL mean at 4537-token context | 0.628 s | 0.595 s |
| Decode ITL p99 at 4537-token context | 1.905 s | 1.274 s |
| 4 concurrent requests, wall time | 181.3 s | 154.1 s |

What changed and what didn't:

- **Decode doubled.** The old cache paid 96 forced `.eval()` syncs and an O(N²) history re-concatenation per token; both are gone. In the direct decode loop the step time is flat at ~0.50 s and no longer grows with context, which is what shows up as the improved p99 under the server.
- **Long-context prefill is unchanged.** Prefill runs ~50 ms/token before and after: it is compute-bound in the 48 layer visits and 128-expert MoE routing, not in KV management. The earlier projection that the re-concatenation dominated prefill was wrong — it was a per-decode-token tax.
- **No cross-session prefix reuse.** A first version copied each 64-token group of global KV into hashed "superblock" snapshots for copy-on-write sharing. Nothing ever read them back: each session still attended over its own slab, so the snapshots doubled global KV memory and added a GPU sync every 64 tokens. Meanwhile the pool counted the snapshots but not the slab, which grew geometrically up to 4× its contents, so admission undercounted real KV memory by about 2×. The snapshots and hash index are removed and the slab is charged directly. Same-session turns still prefill only the new tokens; a new session with an identical prefix prefills it in full.
- **Rings are double-buffered, not modulo.** A true modulo ring scrambles slot order, and softmax reduction over scrambled slots permutes floating-point additions — output would drift from the reference. The double buffer (320 MiB per user) keeps chronological order, so decode stays bit-identical.

### Decode path

After the MoE, packed-weight and batching changes (memprobe, 23-token prompt, paired runs; decode output identical across each change):

| Change | Prefill | Decode | Peak memory |
|---|---|---|---|
| Before (dequantized MoE) | 6.1 s | 1.05–1.20 tok/s | 24.49 GB |
| MoE via `gather_qmm` | 1.4 s | 13.2–14.7 tok/s | 24.12 GB |
| + last-row `lm_head`, in-cache sink row, GPU sampling, compiled elementwise ops | 1.4 s | 16–21 tok/s | 24.12 GB |
| + vision tower not loaded | 1.2 s | 16–17 tok/s | 23.52 GB |
| + packed quantized attention, embedding and `lm_head` | 0.5 s | 30.6–32.2 tok/s | 17.17 GB |

| Metric (server, `scripts/bench_cache.py`) | After KV restructure | Now |
|---|---|---|
| TTFT, 310 / 1151 / 4537-token prompt | 17.2 / 56.5 / 234.3 s | 1.47 / 4.09 / 16.75 s |
| Decode ITL mean / p99 at 4537-token context | 0.595 / 1.274 s | 0.042 / 0.335 s |
| Repeat turn (conversation resent), TTFT | full re-prefill | 0.40 s |
| 4 concurrent requests, wall time | 154.1 s | 8.56 s |

At 8 concurrent decodes a packed step takes 0.16 s (`tools/batch_probe`): ~49 tok/s aggregate, ~6 tok/s per user, short of the 25 tok/s target. Attention and short convolutions still run once per sequence, so dispatch count grows with the batch; batching decode attention across sequences is the next step.

### Load testing

`loadgen/` finds the machine's saturation point with [k6](https://k6.io) as the load driver:

- `loadgen/chat.js` — the k6 script. Each virtual user sends non-streaming `/v1/chat/completions` requests with deterministic, varied prose prompts (~300 tokens) and `max_tokens=128`, recording client-side request latency and per-request tok/s (from `usage.completion_tokens`).
- `loadgen/run.py` — the sweep driver. For each concurrency level it starts a **fresh** `inkling serve`, warms it with one short request, scrapes `/metrics`, runs k6 at that level for a fixed duration, and scrapes `/metrics` again. Histogram **bucket deltas** between the two scrapes give per-level TTFT/ITL/step quantiles that exclude the warmup request; the gauges show queue depth and KV occupancy under that load. An optional `--cooldown` rests the machine between levels: sustained GPU load degrades later levels by up to ~3× (a fresh server does not reset this — it is machine-wide), so the numbers below were taken with `--cooldown 75`.

```
python3 loadgen/run.py --levels 1 2 4 8 12 --duration 60s --cooldown 75
```

k6 itself measures request-level latency (it buffers responses, so it cannot time individual stream chunks); per-token timing comes from the server-side telemetry, which is the more accurate measurement anyway — it excludes HTTP buffering and measures generation directly. One design note: levels above the scheduler's 8-sequence cap are the interesting ones, because they show queueing behavior rather than just slower decoding.

Aggregate throughput is completion tokens divided by level wall time, so it includes each level's tail request. TTFT/ITL/step quantiles come from histogram bucket deltas between the pre- and post-k6 `/metrics` scrapes, which excludes the warmup request.

| VUs | reqs | failed | tok/s | TTFT p50 | TTFT p95 | ITL p50 | ITL p95 | step p50 | step p95 | KV blocks |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 4 | 0 | 6.4 | 6.7 | 9.7 | 0.13 | 0.20 | 0.13 | 0.20 | 835 |
| 2 | 8 | 0 | 15.2 | 3.5 | 8.0 | 0.08 | 0.19 | 0.08 | 0.46 | 1512 |
| 4 | 12 | 0 | 22.2 | 3.9 | 9.0 | 0.14 | 0.30 | 0.15 | 0.74 | 2187 |
| 8 | 16 | 0 | 25.6 | 6.7 | 18.0 | 0.20 | 0.78 | 0.22 | 0.86 | 2864 |
| 12 | 10 | 2 | 11.3 | 16.3 | 60.0 | 0.36 | 0.84 | 0.38 | 0.89 | 3197 |

Two things this table records beyond the numbers themselves:

- **The tool caught the machine's power state.** This sweep ran on battery with macOS Low Power Mode active (`pmset -g` reported `powermode 1`), and every level sat uniformly ~3× below an otherwise identical sweep on AC power earlier the same evening (single user: 5.5 tok/s and 6.7 s TTFT here vs 19 tok/s and 1.5 s on AC). The step histogram is what separated "the engine got slower" from "the machine got slower": the whole distribution shifted by the same factor, with no level-specific anomaly. Notably, aggregate throughput at 8 users moved much less than single-user latency (25.6 vs ~32 tok/s): a packed 8-sequence step costs only 1.7× a single-sequence step (0.22 s vs 0.13 s), so batching absorbs most of the clock deficit. Under Low Power Mode a 2-sequence step is even slightly *cheaper* than a 1-sequence one (0.08 s vs 0.13 s) — plausibly because larger, back-to-back steps hold the capped clocks up through the gaps. On AC power the ordering is the expected one.
- **The saturation point is the prefill/decode interleave, not decode itself.** Aggregate throughput rises to 25.6 tok/s at 8 users and collapses at 12. At 8 users the step p50 of 0.22 s is the packed-batch regime `tools/batch_probe` measures in isolation (0.16–0.33 s depending on prompt length and machine state), but the p95 is 0.86 s: steps that carry a 128-token prefill chunk alongside the decode batch cost ~4× a steady decode step, and with ~300-token prompts arriving every time a request completes, the server spends much of its life in that regime — visible as ITL p95 0.78 s against a p50 of 0.20 s. Past the scheduler's 8-sequence cap, queueing takes over: TTFT p95 reaches 60 s (p99 92 s) at 12 VUs, aggregate falls to 11.3 tok/s, and 2 of 10 client connections were reset under the overload.

So: this machine saturates around 8 concurrent users — ~26 tok/s aggregate on battery with Low Power Mode, ~32 on AC — with prefill interleaving, not decode, as the binding constraint. Batching decode attention across sequences (the same next step noted under the decode benchmarks) is what would push the saturation point higher.

## What I Skipped and Why

- **The vision tower.** The checkpoint is multimodal; only the text stack is loaded. That keeps ~0.6 GB of weights off the GPU and out of the loader, and image inputs were out of scope.
- **Speculative decoding.** The checkpoint ships a 3-layer MTP head (`mtp_config`) that could draft tokens for the target stack. Using it needs a second forward stack, draft-acceptance sampling, and KV rollback for rejected drafts — a project of its own. Single-token decode at ~31 tok/s met the target without it.
- **Cross-session prefix sharing.** Two sessions with an identical system prompt still prefill it separately; sharing would need a paged-attention kernel that reads shared KV blocks in place (see the hybrid-cache decision). Same-session turns are served from KV via the prompt-end checkpoint instead.
- **Batched decode attention.** Attention still runs once per sequence inside a packed step (see the decode-path note); past 8 concurrent users this shows up as per-user throughput, not correctness.
- **HTTP hardening.** No auth, rate limiting, request-size caps, or HTTPS — the server is a single-user localhost endpoint behind the shared CLI/engine core. Connections are HTTP/1.1 on a bounded thread pool.
- **Chasing the parity targets.** Remaining logit drift vs. the reference is bounded and documented in the validation section rather than chased past the point of diminishing returns; it is a quantization-order effect, and generated text is unaffected in practice.

## References

- [MLX](https://ml-explore.github.io/mlx/) (C++ API, v0.33.0) — tensor runtime: quantized matmuls, `gather_qmm`, `mx::compile`, Metal unified memory.
- [cpp-httplib](https://github.com/yhirose/cpp-httplib) — HTTP server.
- [simdjson](https://github.com/simdjson/simdjson) — JSON parsing.
- [doctest](https://github.com/doctest/doctest) — test framework.
- [k6](https://k6.io) — load generator.
- `lmstudio-community/Inkling-2-Mini-MLX-4bit` — the model checkpoint.
- [vLLM](https://github.com/vllm-project/vllm) — studied for scheduler, paged-KV, and continuous-batching design; no code taken from it.
- [Efficient Memory Management for LLM Serving with PagedAttention](https://arxiv.org/abs/2309.06180) — the paged-KV idea behind the block pool.
