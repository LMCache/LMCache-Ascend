# MP Mode on Ascend NPU

This document has moved to the upstream LMCache documentation:

- [MP mode on Ascend NPU](https://docs.lmcache.ai/platform/devices/npu/mp_mode.html)

The source lives at `docs/source/platform/devices/npu/mp_mode.rst` in the
[LMCache repository](https://github.com/LMCache/LMCache).

In-process (non-MP) documentation in this repository is unchanged. Note that
the formal implementation of CacheBlend is on the `dsv4_support_045` branch.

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

### Configuration parameters

Selective blending parameters are configured on the **vLLM client side** inside
`--kv-transfer-config` (`kv_connector_extra_config`), not on `lmcache server`:

| Parameter (`kv_connector_extra_config`) | Default | Description |
|---|---|---|
| `lmcache.mp.blend_recompute_ratio` | `0.15` | Fraction of non-prefix cached tokens selected for recomputation after the check layer (`0.0` skips selective recomputation on hits). |
| `lmcache.mp.blend_check_layer` | `1` | Transformer layer index used to compute K deviation for token selection. |
| `lmcache.mp.blend_merge_tail` | `false` | Merge the uncached prompt suffix into selective prefill (requires `MergedBlendWorker`). |
| `lmcache.mp.mla_accuracy_reference` | `false` | Opt-in flag required for DeepSeek V3 MLA selective blending. |

Example `kv_connector_extra_config` snippet when launching `vllm serve` (or
passing `KVTransferConfig` in Python):

```json
{
  "kv_connector": "MPSelectiveBlendConnector",
  "kv_connector_module_path": "lmcache_ascend.integration.vllm.mp_selective_blend",
  "kv_role": "kv_both",
  "kv_connector_extra_config": {
    "lmcache.mp.blend_recompute_ratio": 0.15,
    "lmcache.mp.blend_check_layer": 1
  }
}
```

On the **LMCache server side**, pass CLI flags such as `--engine-type blend`,
`--chunk-size`, `--l1-size-gb`, and `--eviction-policy` when starting
`lmcache server`. Changing `lmcache.mp.blend_recompute_ratio` or
`lmcache.mp.blend_check_layer` only requires updating the vLLM connector
configuration.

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

### CPU affinity for TTFT measurements

In our DeepSeek V3.1 TP16 experiments, some CPU cores handled thousands of
Ascend submission-queue interrupts (`sq_send_trigger_irq`) per second. When a
vLLM worker's main thread shares one of these cores, interrupt handling can
delay its next NPU submission. If one rank submits a tensor-parallel
`all_reduce` late, the other ranks must wait for it. This can increase the
time to first token (TTFT) even when the model and inputs stay the same.

For the reference runs, we kept each worker's main thread on its original
NUMA node and excluded interrupt-heavy cores from its allowed CPU list.
Once per second, the benchmark harness checked the IRQ routes and counters.
It excluded any core that was the sole target of an SQ IRQ, plus any core
handling at least 100 SQ interrupts per second in total. Neither the MuSiQue benchmark
[`benchmark/v1/rag/mp_cacheblend.py`](../../benchmark/v1/rag/mp_cacheblend.py)
nor the single-NPU example
[`examples/blending/mp_cacheblend.py`](../../examples/blending/mp_cacheblend.py)
applies this extra binding automatically.

To check placement during warmup, take a worker PID from the vLLM log and
run these commands where that PID and the host IRQ counters are visible:

```bash
read -rp "vLLM TP worker PID: " worker_pid
taskset -pc "$worker_pid"
lscpu -e=CPU,NODE
grep -E 'CPU0|sq_send_trigger_irq' /proc/interrupts
```

Sample the counters twice, one second apart, to see which CPU columns are
active. For each rank, choose CPUs from its original, job-allowed NUMA-local
mask that avoid the busy IRQs. Apply the list with
`taskset -pc "$cpu_list" "$worker_pid"`, then read it back with
`taskset -pc "$worker_pid"`. Repeat the check during the run if IRQ routes
change. Use the same placement policy for A, B, D15 and D0 when comparing
TTFT, and record the masks with the results.
