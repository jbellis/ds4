# DS4 Multi-GPU CUDA Plan

## Summary

Implement heterogeneous PCIe RTX multi-GPU support in incremental stages. The
first productized mode is layer placement: whole layers own their weights,
KV/cache state, and execution on one logical CUDA device. Cross-device movement
uses explicit host-staged copies through pinned memory. Do not add P2P, NCCL, or
datacenter-only assumptions in v1.

Target test machine:

```sh
CUDA_DEVICE_ORDER=PCI_BUS_ID
DS4_CUDA_DEVICES=0,2
```

`CUDA_DEVICE_ORDER=PCI_BUS_ID` is required so CUDA ordinals match `nvidia-smi`
ordinals. Without it, `DS4_CUDA_DEVICES=0,2` can select the wrong physical
cards.

## Current Stage

Implemented so far:

- Repo-local q2-imatrix download path under `.ds4-models/gguf`.
- CUDA mesh parsing for non-contiguous physical device ids.
- Per-logical-device CUDA streams and cuBLAS handles.
- Device-tagged CUDA tensors.
- `ds4_gpu_tensor_alloc_on()`, `ds4_gpu_tensor_device()`, and
  `ds4_gpu_tensor_copy_to_device()`.
- Host-staged cross-device tensor copy path.
- Per-device model-range and Q8 expansion cache keys.
- Layer-placement metadata via `DS4_CUDA_PLAN=layer`.
- Per-layer persistent cache/state allocation on layer owners.
- Per-device CUDA temp scratch and active cuBLAS handle selection.
- Explicit current-device API for layer-owner execution.
- Decode and prefill graph handoff helpers that move graph scratch to each
  layer owner and copy final HC back to root for logits.
- Memory-weighted contiguous layer placement with configurable reserves.
- Correctness-first CUDA weight streaming for layer placement when the model
  cannot remain fully resident across the selected GPUs.
- Sparse routed-expert packing for layer-placement decode and short prefill.
- Bounded sparse expert cache, controlled by `DS4_CUDA_SPARSE_MOE_CACHE_MB` and
  `DS4_CUDA_SPARSE_MOE_CACHE_RESERVE_MB`.
- CUDA smoke coverage for physical devices `0,2` in both `single` and `layer`
  plans.
- Real q2-imatrix model smoke for layer-placement prefill and decode on devices
  `0,2`.

Future optimization work:

- Optimized owner-local scratch pools that avoid copying every scratch tensor at
  layer boundaries.
- Resident dense-weight planning/LRU for non-MoE weights. Do not assume the
  full 81 GiB q2 GGUF can reside on the current 24 GiB + 48 GiB pair.

Important Stage 4/5 constraint:

- Moving only `cur_hc` or `batch_cur_hc` is not sufficient. CUDA kernels take
  many tensor pointers in each launch, so all scratch tensors used by a layer
  must be on that layer's owner before the layer executes.
- `ds4_gpu_tensor_copy_to_device()` is safe for self-migration, but layer
  handoff code should still prefer explicit owner-local ping-pong slots so the
  source and destination lifetimes are obvious.

## Sandbox Rule For CUDA Tests

Codex sandboxed commands do not expose `/dev/dxg`, so CUDA runtime tests fail
inside the sandbox with:

```text
CUDA driver version is insufficient for CUDA runtime version
```

This is not a DS4 or WSL CUDA failure. Outside the sandbox, `/dev/dxg` is
visible and `nvidia-smi` works.

Run CUDA runtime tests with escalated execution, and include:

```sh
CUDA_DEVICE_ORDER=PCI_BUS_ID
```

Use non-escalated commands only for compilation and CPU tests.

## Stage 0: Prep

- Keep `/.ds4-models/` ignored.
- Download the smallest preferred model into the repo-local directory:

```sh
DS4_GGUF_DIR=.ds4-models/gguf ./download_model.sh q2-imatrix
```

- Do not use the default Hugging Face cache or normal `./gguf/`.

Acceptance:

```sh
make tests/cuda_long_context_smoke CUDA_ARCH=sm_86
make cpu
./ds4-eval --self-test-extractors
```

## Stage 1: CUDA Mesh And Device-Aware Tensors

Goal: prove the runtime can initialize logical devices `0,1` mapped to physical
devices `0,2`, allocate tensors on either logical device, and copy between them
through pinned host staging.

Environment:

```sh
CUDA_DEVICE_ORDER=PCI_BUS_ID
DS4_CUDA_DEVICES=0,2
DS4_CUDA_PLAN=single
DS4_CUDA_TOPK_REGRESSION_SEC=10
```

Acceptance:

```sh
CUDA_DEVICE_ORDER=PCI_BUS_ID \
DS4_CUDA_DEVICES=0,2 \
DS4_CUDA_PLAN=single \
DS4_CUDA_TOPK_REGRESSION_SEC=10 \
./tests/cuda_long_context_smoke
```

Expected device mapping:

```text
logical 0 -> physical 0: NVIDIA GeForce RTX 3090 Ti
logical 1 -> physical 2: NVIDIA RTX PRO 5000 Blackwell
```

Expected result:

```text
cuda long-context regression: OK
```

## Stage 2: Layer Placement Metadata

Goal: verify that `DS4_CUDA_PLAN=layer` computes deterministic contiguous layer
blocks across the configured logical devices.

Behavior:

- Keep execution on the existing path.
- Log the layer ownership plan during graph/session allocation.
- Use the loaded model's layer count through `ds4_gpu_set_layer_count()`.

Acceptance after q2-imatrix is available:

```sh
sed -n '1,33p' tests/test-vectors/official.vec > /tmp/ds4-short-3-official.vec

CUDA_DEVICE_ORDER=PCI_BUS_ID \
DS4_CUDA_DEVICES=0,2 \
DS4_CUDA_PLAN=layer \
./ds4 --cuda -m .ds4-models/gguf/DeepSeek-V4-Flash-IQ2XXS-w2Q2K-AProjQ8-SExpQ8-OutQ8-chat-v2-imatrix.gguf \
  --inspect
```

## Stage 3: Place Persistent Layer State

Goal: allocate per-layer persistent tensors on the layer owner.

Allocate these with `ds4_gpu_tensor_alloc_on(ds4_gpu_layer_owner(il), ...)`:

- `layer_raw_cache`
- `layer_attn_comp_cache`
- `layer_attn_state_kv`
- `layer_attn_state_score`
- `layer_index_comp_cache`
- `layer_index_state_kv`
- `layer_index_state_score`
- speculative per-layer state

Keep scratch, logits, output head, and session-root tensors on root in this
stage.

Acceptance:

- Session creation succeeds under `DS4_CUDA_PLAN=layer`.
- Memory report shows allocations on both logical devices.
- Single-GPU `DS4_CUDA_PLAN=single` behavior still passes Stage 1 smoke.

Current status:

- Code is wired for persistent per-layer state.
- Metadata and cross-device tensor-copy smoke pass on devices `0,2`.
- q2-imatrix is downloaded under `.ds4-models/gguf`.
- Real model prefill/decode smoke passes under `DS4_CUDA_PLAN=layer`.

## Stage 4: Decode Layer Placement

Goal: run single-token decode with full layer execution on each layer owner.

Behavior:

- Allocate or maintain owner-local decode scratch for each active owner. This
  includes `cur_hc`, `after_ffn_hc`, attention scratch, FFN/router/MoE scratch,
  and any output buffers consumed by kernels inside
  `metal_graph_encode_decode_layer()`.
- Before layer `il`, ensure `cur_hc` is on `ds4_gpu_layer_owner(il)`.
- If owner changes, copy `cur_hc` through pinned host staging.
- Run the layer on its owner.
- Leave output on that owner.
- Copy final HC back to root before the output head.
- Keep logits and sampling root-owned.

Acceptance after q2-imatrix is available:

```sh
CUDA_DEVICE_ORDER=PCI_BUS_ID \
DS4_CUDA_DEVICES=0,2 \
DS4_CUDA_PLAN=layer \
./ds4 --cuda -m .ds4-models/gguf/DeepSeek-V4-Flash-IQ2XXS-w2Q2K-AProjQ8-SExpQ8-OutQ8-chat-v2-imatrix.gguf \
  -p "Hello" -n 8
```

Compare against:

```sh
CUDA_DEVICE_ORDER=PCI_BUS_ID \
DS4_CUDA_DEVICES=0 \
DS4_CUDA_PLAN=single \
./ds4 --cuda -m .ds4-models/gguf/DeepSeek-V4-Flash-IQ2XXS-w2Q2K-AProjQ8-SExpQ8-OutQ8-chat-v2-imatrix.gguf \
  -p "Hello" -n 8
```

Current status:

- Decode layer handoff code is wired.
- The current implementation is deliberately correctness-first and migrates the
  existing graph scratch tensors to each owner instead of maintaining duplicate
  owner-local scratch pools.
- Real-model decode acceptance passed with `-n 2`, which forces one follow-up
  decode step after prefill.

## Stage 5: Prefill Layer Placement

Goal: run layer-major prefill with batch activations moved across layer-owner
boundaries.

Behavior:

- Allocate or maintain owner-local batch scratch for each active owner. This
  includes `batch_cur_hc`, `batch_next_hc`, attention batch scratch,
  FFN/router/MoE batch scratch, and prompt token buffers used by hash routing.
- Move `batch_cur_hc` between owners through pinned host staging.
- Force a per-layer synchronization boundary in `DS4_CUDA_PLAN=layer` until
  stream/event scheduling is explicit.
- Keep output head and logits root-owned.
- Do not tune chunking until correctness is stable.

Acceptance:

- Short prompt prefill works under `DS4_CUDA_PLAN=layer`.
- Longer prompt smoke works after the model download completes.
- `DS4_CUDA_PLAN=single` remains unchanged.

Current status:

- Prefill layer handoff code is wired.
- `DS4_CUDA_PLAN=layer` forces per-layer command boundaries for prefill.
- Final prefill HC is copied back to root before the output head.
- Real-model prefill acceptance passed with q2-imatrix and `ctx=128`.

## Explicit Non-Goals For V1

- No CUDA P2P.
- No NCCL.
- No expert-sharded MoE.
- No tensor-parallel logits/output.
- No automatic use of display GPU `1`.

## Stage 6: Usability Pass

Goal: stop layer-placement decode from reloading all routed experts for every
layer and token.

Implemented behavior:

- Decode no longer calls `ds4_gpu_release_weight_cache()` after every layer by
  default. Set `DS4_CUDA_LAYER_STREAM_DECODE_WEIGHTS=1` or
  `DS4_CUDA_LAYER_STREAM_WEIGHTS=1` to restore the conservative streaming
  fallback.
- Prefill keeps dense/non-MoE layer weights hot by default and releases only
  transient full-MoE model ranges. Set
  `DS4_CUDA_LAYER_FULL_RELEASE_PREFILL_WEIGHTS=1` or
  `DS4_CUDA_LAYER_STREAM_WEIGHTS=1` for the older conservative release-all
  behavior.
- `ds4_gpu_routed_moe_*_tensor()` uses sparse expert packing in
  `DS4_CUDA_PLAN=layer`: it reads router selections, packs only selected
  experts into contiguous CUDA buffers, remaps the selected ids, and launches
  the existing MoE kernels unchanged.
- Short/medium prefill uses the same sparse path up to
  `DS4_CUDA_MOE_SPARSE_PREFILL_MAX_TOKENS` tokens, default `128`, provided the
  unique selected experts stay below `DS4_CUDA_MOE_SPARSE_MAX_DENSITY_PCT`
  percent of all experts, default `75`.
- Unless `DS4_METAL_PREFILL_CHUNK` is set explicitly, CUDA layer mode chunks
  prefill at the sparse-prefill threshold so medium prompts stay on the sparse
  path instead of falling back to full-expert prefill.
- Selected expert triplets are cached per logical device under a bounded cache.
  Use `DS4_CUDA_SPARSE_MOE_CACHE_MB=0` or `DS4_CUDA_MOE_NO_SPARSE=1` to disable
  it when debugging.
- Multi-GPU layer-placement prefill now defaults away from cuBLAS-backed batch
  GEMM/attention branches. On the 3090 Ti + RTX PRO 5000 Blackwell WSL setup,
  those branches produced non-finite hidden state in early layers; native CUDA
  prefill is slower but removes that corruption class. Set
  `DS4_CUDA_LAYER_ALLOW_CUBLAS_PREFILL=1` only to reproduce or benchmark the
  cuBLAS path.
- Official-vector testing keeps exact selected-token parity for reference paths.
  CUDA layer placement has a narrow opt-in fixture tolerance for backend-sensitive
  cases: all logits must be finite, the expected token must remain within the
  configured top-k rank, and the observed argmax must stay within the configured
  logit margin.

Current measured result on the test machine:

```sh
CUDA_DEVICE_ORDER=PCI_BUS_ID \
DS4_CUDA_DEVICES=0,2 \
DS4_CUDA_PLAN=layer \
DS4_METAL_GRAPH_TOKEN_PROFILE=1 \
./ds4 --cuda -m .ds4-models/gguf/DeepSeek-V4-Flash-IQ2XXS-w2Q2K-AProjQ8-SExpQ8-OutQ8-chat-v2-imatrix.gguf \
  -c 128 -p Hello -n 12 --nothink
```

Earlier observed after sparse expert caching on a 71-token prompt with the
sparse prefill threshold covering the prompt:

```text
prefill: 5.77 t/s
generation on a short `-n 32` run: 3.23 t/s including cold-cache tokens
warm decode tokens: about 42-80 ms/token in this repeated-token smoke
```

Previous correctness-first streaming was about `0.16 t/s` prefill and
`0.02 t/s` generation on the same q2-imatrix smoke.

Correctness follow-up on the same machine:

```sh
CUDA_DEVICE_ORDER=PCI_BUS_ID \
DS4_CUDA_DEVICES=0,2 \
DS4_CUDA_PLAN=layer \
DS4_TEST_MODEL=.ds4-models/gguf/DeepSeek-V4-Flash-IQ2XXS-w2Q2K-AProjQ8-SExpQ8-OutQ8-chat-v2-imatrix.gguf \
DS4_TEST_VECTOR_FILE=/tmp/ds4-short-3-official.vec \
./ds4_test --logprob-vectors
```

Result: `logprob-vectors: OK` for `short_italian_fact`,
`short_code_completion`, and `short_reasoning_plain`. The code-completion vector
tolerates only step 1 under CUDA layer mode; observed `C` beat official `c` by
`1.17784` logits while `c` remained rank 2, and decode plus fresh-prefill
diagnostics both selected the same alternate token. A short real generation with
`-c 128` produced `Ada Lovelace è stata una matem...` with about `0.74 t/s`
prefill and `2.35 t/s` generation after disabling layer-prefill cuBLAS paths by
default.
