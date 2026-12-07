# MP Mode on Ascend NPU

This document has moved to the upstream LMCache documentation:

- [MP mode on Ascend NPU](https://docs.lmcache.ai/platform/devices/npu/mp_mode.html)

The source lives at `docs/source/platform/devices/npu/mp_mode.rst` in the
[LMCache repository](https://github.com/LMCache/LMCache).

In-process (non-MP) documentation in this repository is unchanged.

## Experimental selective blend (Qwen3 & DeepSeek V3 MLA)

`MPSelectiveBlendConnector` supports dense, unquantized Qwen3 (NHD KV) and
opt-in DeepSeek V3 MLA (`lmcache.mp.mla_accuracy_reference=true`), with eager
execution, synchronous scheduling, one sequence, and APC disabled.
Selective prefill preserves the scheduler-confirmed prefix and recomputes all
mandatory uncached positions.

To avoid a second full-model forward for the uncached suffix, enable
`lmcache.mp.blend_merge_tail=true` together with `MergedBlendWorker`
(`lmcache_ascend.integration.vllm.merged_blend_worker.MergedBlendWorker`).

Document precomputation must avoid recursively blending earlier documents.
With the accompanying LMCache connector support, pass request-level
`kv_transfer_params={"lmcache.skip_load": true}` during precomputation to
bypass cache lookup and compute fresh KV while retaining normal cache stores.

### Run a non-prefix hit on one NPU

Install the matching LMCache and LMCache-Ascend builds with MP CacheBlend support
in the Ascend vLLM environment. From the repository root, start the MP server in
one terminal and leave it running:

```bash
lmcache server --transport zmq --host 127.0.0.1 --port 25661 --http-port 25662 \
    --engine-type blend --chunk-size 256 --l1-size-gb 2 --l1-init-size-gb 2 \
    --eviction-policy LRU
```

In a second terminal using the same environment, run the
[Qwen3-8B example](../../examples/blending/mp_cacheblend.py):

```bash
VLLM_WORKER_MULTIPROC_METHOD=spawn \
    python examples/blending/mp_cacheblend.py --model /path/to/Qwen3-8B
```

The first request stores a passage's KV. The second uses the same passage token
IDs after an instruction. The script prints the QA request ID and passage
positions. Find the corresponding `MP_BLEND_EVENT` with `event: "lookup"` in the
vLLM logs. Its `planned_segments` should contain a non-empty range inside the
printed passage positions. The corresponding `selective_prefill_complete` event
should report `full_recompute_fallback: false`.

For the A, B, D15, and D0 comparisons, see the
[MP MuSiQue benchmark](../../benchmark/v1/rag/README.md#ascend-mp-cacheblend-musique).
