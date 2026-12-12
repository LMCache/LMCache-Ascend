# Ascend MP CacheBlend on one NPU

[`mp_cacheblend.py`](./mp_cacheblend.py) shows how Qwen3-8B reuses a cached passage
at a different position in a prompt. The first request stores the passage's KV.
The second adds an instruction before the same passage and asks a question about it.

Follow the [MP guide](../../docs/mp_mode/README.md#run-a-non-prefix-hit-on-one-npu)
to start the LMCache server in blend mode. Leave it running, then open a second
terminal in the same environment and run this command from the repository root:

```bash
VLLM_WORKER_MULTIPROC_METHOD=spawn \
    python examples/blending/mp_cacheblend.py --model /path/to/Qwen3-8B
```

The script prints the QA request ID and the passage's token positions. To verify
a non-prefix hit, find that request's lookup event in the vLLM log and check
that `planned_segments` contains a range within the printed passage positions.
