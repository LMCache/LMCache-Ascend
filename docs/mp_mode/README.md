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
