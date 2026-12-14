# SPDX-License-Identifier: Apache-2.0
"""Show a non-prefix KV hit with Ascend MP CacheBlend on one NPU."""

# Standard
from time import time_ns
import argparse

# Third Party
from vllm import LLM, SamplingParams
from vllm.config import KVTransferConfig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen3-8B")
    parser.add_argument("--port", type=int, default=25661)
    args = parser.parse_args()

    llm = LLM(
        model=args.model,
        dtype="bfloat16",
        enforce_eager=True,
        async_scheduling=False,
        enable_prefix_caching=False,
        max_num_seqs=1,
        max_model_len=4096,
        kv_transfer_config=KVTransferConfig(
            kv_connector="MPSelectiveBlendConnector",
            kv_connector_module_path=(
                "lmcache_ascend.integration.vllm.mp_selective_blend"
            ),
            kv_role="kv_both",
            kv_connector_extra_config={
                "lmcache.mp.host": "tcp://127.0.0.1",
                "lmcache.mp.port": args.port,
                "lmcache.mp.mp_transfer_mode": "lmcache_driven",
            },
        ),
    )
    tokenizer = llm.get_tokenizer()
    opening = tokenizer.encode(
        "Use the passage to answer the question.\nPassage:\n",
        add_special_tokens=False,
    )
    document = tokenizer.encode(
        "".join(
            f"Notebook entry {i}: the launch code is sapphire.\n" for i in range(64)
        ),
        add_special_tokens=False,
    )
    question = tokenizer.encode(
        "\nQuestion: What is the launch code?\nAnswer:", add_special_tokens=False
    )
    salt = str(time_ns())
    llm.generate(
        {"prompt_token_ids": document, "cache_salt": salt},
        SamplingParams(
            temperature=0,
            max_tokens=1,
            extra_args={"kv_transfer_params": {"lmcache.skip_load": True}},
        ),
        use_tqdm=False,
    )
    result = llm.generate(
        {"prompt_token_ids": opening + document + question, "cache_salt": salt},
        SamplingParams(temperature=0, max_tokens=8),
        use_tqdm=False,
    )[0]
    print(f"QA request {result.request_id}: {result.outputs[0].text}")
    start = len(opening)
    print(f"Document positions in QA: [{start}, {start + len(document)})")


if __name__ == "__main__":
    main()
