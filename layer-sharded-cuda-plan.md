# Layer-Sharded CUDA Plan

## Goal

Add an opt-in CUDA execution mode for systems where the model weights fit across
the available GPUs, but not necessarily on one GPU. The optimized path should
keep each layer's weights resident on the GPU that owns that layer, execute
layers serially, and copy only the hidden state when execution crosses a device
boundary.

The slow fallback remains the existing CUDA model-range paging path: if a weight
range cannot be resident on its owning GPU, inference should still work by
loading or copying that range on demand. That path is allowed to be slow.

## Non-Goals

- Do not add tensor parallelism, pipeline parallelism, or microbatch scheduling.
- Do not add sparse expert caches, GPU pointer tables, or per-token expert
  residency logic in the first PR.
- Do not port profiling scaffolding or default-behavior changes from the
  research branch.
- Do not change CPU, Metal, or default single-GPU CUDA behavior.
- Do not support MTP/speculative decode in layer-sharded mode initially.

## Public Interface

Layer sharding should be explicit and disabled by default.

- `DS4_CUDA_PLAN=layer`: enables layer-sharded CUDA mode.
- `DS4_CUDA_DEVICES=0,1,...`: physical CUDA device ids in logical execution
  order.
- `DS4_CUDA_LAYER_SPLITS=s0,s1,...`: optional contiguous layer split points.
  Layers `[0, s0)` run on logical device 0, `[s0, s1)` on logical device 1, and
  so on. If omitted, the runtime may choose contiguous splits from per-layer
  resident weight bytes and available memory.
- `DS4_CUDA_ROOT=<logical-device-index>`: optional root/output device. Defaults
  to the last logical device.
- `DS4_CUDA_LAYER_STRICT_RESIDENT=1`: fail initialization if any planned weight
  range cannot be made resident. By default, continue with paging fallback.
- `DS4_CUDA_LAYER_VERBOSE=1`: print the selected devices, layer ownership,
  resident bytes per device, and fallback range count.

Add only one GPU API surface if needed by `ds4.c`:

```c
ds4_gpu_tensor *ds4_gpu_tensor_alloc_on(int logical_device, uint64_t bytes);
```

`ds4_gpu_tensor_alloc()` remains the default/root-device allocation API, so
existing callers continue to behave as before.

## Runtime Design

### Device State

`ds4_cuda.cu` should represent CUDA state per logical device instead of relying
on a single global device context. Per-device state includes:

- CUDA device id and peer-access capability.
- cuBLAS handle.
- Temporary CUDA scratch allocator.
- Model-range cache and accounting.

Model ranges must be keyed by `(logical_device, model_map, offset, bytes)`.
The same model offset may legitimately be resident on more than one GPU for
shared/root tensors.

`ds4_gpu_tensor` should record its owning logical device. Tensor operations set
the CUDA device before touching tensor memory. `ds4_gpu_tensor_copy()` should
support cross-device copies using peer copy when available and a host-staged
fallback otherwise.

### Layer Ownership

`ds4.c` should compute and store:

- `layer_device[DS4_MAX_LAYER]`
- `root_device`
- one layer-sharded-mode flag

Only contiguous partitions are supported. The implementation should reject
empty or non-monotonic split ranges with a clear error.

### Tensor Placement

Persistent per-layer state belongs on the owning layer device:

- raw/SWA attention caches
- compressor/indexer caches
- attention/indexer state tensors

Layer scratch should be available on the current layer's device without copying
large scratch buffers between GPUs. The practical shape is a per-device graph
workspace for reusable layer temporaries. The current hidden state is the only
large runtime tensor that moves across ownership boundaries.

Root/output tensors belong on `root_device`.

### Weight Residency

Add a preload pass after graph/model initialization:

1. Enumerate the model tensor ranges consumed by each layer.
2. Assign each range to that layer's owner.
3. Assign embedding and output-head ranges to their consumer devices.
4. Cache each range on the assigned device using the existing model-range cache
   machinery, extended to be per-device.
5. Record any range that cannot be cached.

If all ranges for a layer are resident, kernels should read device-resident
weights for that layer. If a range is not resident and strict mode is off,
existing `cuda_model_range_ptr` behavior handles it through paging/copy fallback.

This is why the first PR should not include a sparse expert cache. In the
optimized target case, full routed expert tensors for the owning layer are
resident, and the existing routed-MoE kernel can use the GPU-selected expert ids
without a CPU-side selected-index readback or pointer-table construction.

### Execution Flow

Decode and prefill remain serial by layer.

For each layer:

1. Set the current CUDA logical device to `layer_device[il]`.
2. Ensure the current hidden-state tensor is on that device.
3. Run the existing attention and FFN/MoE sequence using that device's
   workspace and model-range cache.
4. Leave the resulting hidden state on the layer's device.

When the next layer is on a different device, copy only the hidden state to the
next device's workspace. Before the output head, copy the final hidden state to
`root_device` if needed.

MTP/speculative decode should fail clearly in layer mode until the plain
prefill/decode path is correct and benchmarked.

## Implementation Order

1. Add device parsing, logical-device state, and tensor ownership in
   `ds4_cuda.cu`.
2. Add `ds4_gpu_tensor_alloc_on()` and cross-device tensor copy support.
3. Add layer-plan parsing and graph-owned `layer_device[]` state in `ds4.c`.
4. Place persistent per-layer graph tensors on their owner devices and root
   tensors on `root_device`.
5. Extend model-range cache state to be per-device.
6. Add layer weight enumeration and preload.
7. Add hidden-state handoff at layer ownership boundaries.
8. Add strict/verbose diagnostics and unsupported-mode checks.

Each step should preserve default single-GPU behavior when `DS4_CUDA_PLAN` is
unset.

## Test Plan

- Build CUDA after each major step.
- Run existing single-GPU CUDA smoke/tests with `DS4_CUDA_PLAN` unset.
- Run one-device layer mode and compare logits/top token against default CUDA.
- Run two-device layer mode with splits near the beginning, middle, and end of
  the model.
- Verify prefill and decode both cross the split correctly.
- Force a low cache budget with strict mode off and confirm inference still
  works through fallback.
- Repeat with strict mode on and confirm initialization fails with a useful
  resident-weight error.
- Verify verbose mode reports layer ownership, resident bytes per device, and
  hidden-state boundary copy counts.

## Acceptance Criteria

- Default CUDA behavior and public CLI behavior are unchanged unless
  `DS4_CUDA_PLAN=layer` is set.
- In layer mode, the profiler should show one hidden-state transfer per device
  boundary per token or prefill batch, not per layer and not per expert.
- Resident-mode routed MoE should not perform CPU selected-index reads or sparse
  pointer-table preparation.
- If weights fit across the selected GPUs, steady-state decode should be limited
  mainly by the owning GPUs' local memory bandwidth and kernel overhead, not by
  repeated host/device weight paging.
- The PR diff should tell one story: opt-in contiguous layer sharding for
  resident weights, with existing paging retained as correctness fallback.
