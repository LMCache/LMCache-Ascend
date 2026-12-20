# Benchmarking LLM Performance: RAG Use Case

## Ascend MP CacheBlend (MuSiQue)

Run from the repository root in the Ascend vLLM environment described in the
[MP guide](../../../docs/mp_mode/README.md#run-a-non-prefix-hit-on-one-npu).
Use the CacheBlend authors' [MuSiQue input file][musique-data] and the existing RAG
scoring helpers.

| Arm | vLLM configuration | LMCache server |
|---|---|---|
| A | Full prefill with no connector | None |
| B | `LMCacheMPConnector` with prefix reuse | `--engine-type default` |
| D15 | `MPSelectiveBlendConnector`, 15% of non-prefix hits selected for recomputation | `--engine-type blend` |
| D0 | Same connector, 0% of non-prefix hits selected for recomputation | `--engine-type blend` |

For B, run the following server command in a separate terminal. Stop that
server after B, then restart it with `--engine-type blend` for D15 and D0.

```bash
lmcache server --transport zmq --host 127.0.0.1 --port 25661 --http-port 25662 \
    --engine-type default --chunk-size 256 --l1-size-gb 16 --l1-init-size-gb 16 \
    --eviction-policy LRU
```

**Editable parameters:** `lmcache.mp.blend_recompute_ratio` (default `0.15`)
and `lmcache.mp.blend_check_layer` (default `1`) are configurable on the
vLLM connector side via `kv_connector_extra_config`. In `mp_cacheblend.py`,
`D15` and `D0` set
`lmcache.mp.blend_recompute_ratio` to `0.15` and `0.0` while keeping the
default check layer `1`; see
[Configuration parameters](../../../docs/mp_mode/README.md#configuration-parameters)
for editing these values.

Run the appropriate benchmark command for each arm. Use the same model, dataset,
TP and question limit for all four runs.

**TTFT measurements:** The standalone benchmark
[`benchmark/v1/rag/mp_cacheblend.py`](./mp_cacheblend.py) does not monitor SQ interrupts or dynamically adjust worker CPU affinity. In the
DeepSeek TP16 reference runs, a separate harness checked interrupts every
second and adjusted worker main-thread affinity when needed. See the
[CPU affinity guide](../../../docs/mp_mode/README.md#cpu-affinity-for-ttft-measurements)
when comparing your TTFT with those results.

```bash
export VLLM_WORKER_MULTIPROC_METHOD=spawn ACLNN_CACHE_LIMIT=100000
export HCCL_OP_EXPANSION_MODE=AIV
model=/path/to/Qwen3-8B
dataset=/path/to/musique_s.json
results=results/qwen3-8b-mp
mkdir -p "$results"

# Set arm to A, B, D15 or D0 and repeat with the server setting above.
arm=A
python benchmark/v1/rag/mp_cacheblend.py run "$arm" \
    --model "$model" --dataset "$dataset" --tp 1 --limit 150 \
    --output-dir "$results" > "$results/$arm.log" 2>&1

# After all four arms finish:
python benchmark/v1/rag/mp_cacheblend.py summary --output-dir "$results"
```

Use `--limit 1` for a smoke test, `--tp 2` for the Qwen3-32B setup, or
`--tp 16 --mla` for the DeepSeek V3.1 Ascend W8A8 setup. For the MLA D arms,
the benchmark enables tail merging with `MergedBlendWorker`.

B and D prewarm the chat opening, each document, and one candidate first chunk
per document that has enough tokens. Warmup calls use `lmcache.skip_load=true`
and share a per-question cache salt with the formal QA request. All arms use the
same QA token IDs, recorded as a prompt hash in each arm's JSONL file. TTFT uses
vLLM's engine first-token latency for QA, and F1 is the best score against each
question's reference answers. The table counts prefix and non-prefix hits as a
share of all prompt tokens before selection. D hit counts come from the lookup
events in the saved logs.

[musique-data]: https://github.com/YaoJiayi/CacheBlend/blob/main/inputs/musique_s.json
