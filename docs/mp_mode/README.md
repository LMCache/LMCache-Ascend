# MP Mode on Ascend NPU

This document has moved to the upstream LMCache documentation:

- [MP mode on Ascend NPU](https://docs.lmcache.ai/platform/devices/npu/mp_mode.html)

The source lives at `docs/source/platform/devices/npu/mp_mode.rst` in the
[LMCache repository](https://github.com/LMCache/LMCache).

In-process (non-MP) documentation in this repository is unchanged.

## Experimental Qwen3 selective blend controls

`MPSelectiveBlendConnector` supports dense, unquantized Qwen3 with NHD KV,
eager execution, synchronous scheduling, one sequence, and APC disabled.
Its `kv_connector_extra_config` accepts:

| Key | Default | Effect |
| --- | --- | --- |
| `lmcache.mp.blend_selection_metric` | `"k"` | Rank cached tokens by squared FP32 K deviation; `"v"` ranks by V deviation, matching the author's public selection metric. |
| `lmcache.mp.blend_debug_selected_positions` | `false` | If true, include the complete `selected_positions` list in selective-prefill logs for Qwen3 and the experimental MLA path. This copies positions to CPU and can synchronize device execution. By default, only counts are recorded using tensor shape metadata. |
| `lmcache.mp.blend_refresh_check_layer` | `false` | If true, keep all freshly projected KV at the check layer; later layers still update only selected positions. |

These controls allow separate ablations of token selection and check-layer
updates. They do not implement the paper's layerwise I/O pipeline or establish
quality guarantees for Qwen3. Both preserve mandatory uncached positions and
the scheduler-confirmed prefix.

Document precomputation must avoid recursively blending earlier documents.
With the accompanying LMCache connector support, pass request-level
`kv_transfer_params={"lmcache.skip_load": true}` during precomputation to
bypass cache lookup and compute fresh KV while retaining normal cache stores.
