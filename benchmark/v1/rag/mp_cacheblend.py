# SPDX-License-Identifier: Apache-2.0
"""Run or summarize the Ascend MP CacheBlend MuSiQue benchmark."""

# Standard
from pathlib import Path
from statistics import mean
from time import time_ns
import argparse
import hashlib
import json
import random

# Third Party
from utils import build_qa_prompt, build_rag_prompt_tokens, compute_f1, parse_generation
import numpy as np

ARMS = ("A", "B", "D15", "D0")
RECOMPUTE_RATIOS = {"D15": 0.15, "D0": 0.0}
CHUNK_SIZE = 256
SYSTEM_PROMPT = (
    "You will be asked a question after reading several passages. "
    "Please directly answer the question based on the given passages. "
    "Do NOT repeat the question. "
    "The answer should be within 5 words.\nPassages:\n"
)
QUERY_PROMPT = (
    "\n\nAnswer the question directly based on the given passages."
    " Do NOT repeat the question. "
    "The answer should be within 5 words. \nQuestion:"
)


def encode_question(tokenizer, row, index):
    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False)

    # Encode each document once so prewarming and QA share its exact token IDs.
    marker = "LMCACHE_RAG_USER_CONTENT"
    rendered = tokenizer.apply_chat_template(
        [{"role": "user", "content": marker}],
        add_generation_prompt=True,
        thinking=False,
        tokenize=False,
        enable_thinking=False,
    )
    opening, closing = rendered.split(marker)
    documents, query = build_qa_prompt(row, QUERY_PROMPT)
    doc_ids = [encode(document) for document in documents if document]
    prefix = encode(opening + SYSTEM_PROMPT)
    separator = encode(" # # ")
    prompt = build_rag_prompt_tokens(
        prefix, doc_ids, encode(query + closing), separator
    )

    order = list(range(len(doc_ids)))
    random.Random(index).shuffle(order)
    prewarm = [prefix, *(doc_ids[i] for i in order)]
    # Prepare the first complete chunk for each possible opening document.
    for i in order:
        candidate = (prefix + separator + doc_ids[i])[:CHUNK_SIZE]
        if len(candidate) == CHUNK_SIZE:
            prewarm.append(candidate)
    return prompt, prewarm, order


def connector_config(arm, port, mla):
    # Third Party
    from vllm.config import KVTransferConfig

    if arm == "A":
        return None
    extra = {
        "lmcache.mp.host": "tcp://127.0.0.1",
        "lmcache.mp.port": port,
        "lmcache.mp.mp_transfer_mode": "lmcache_driven",
    }
    if arm == "B":
        name = "LMCacheMPConnector"
        module = "lmcache.integration.vllm.lmcache_mp_connector"
    else:
        name = "MPSelectiveBlendConnector"
        module = "lmcache_ascend.integration.vllm.mp_selective_blend"
        extra.update(
            {
                "lmcache.mp.blend_recompute_ratio": RECOMPUTE_RATIOS[arm],
                "lmcache.mp.mla_accuracy_reference": mla,
                "lmcache.mp.blend_merge_tail": mla,
            }
        )
    return KVTransferConfig(
        kv_connector=name,
        kv_connector_module_path=module,
        kv_role="kv_both",
        kv_connector_extra_config=extra,
    )


def run(args):
    # Third Party
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    rows = json.loads(args.dataset.read_text(encoding="utf-8"))[: args.limit]
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    worker_options = {}
    if args.mla and args.arm in RECOMPUTE_RATIOS:
        worker_options["worker_cls"] = (
            "lmcache_ascend.integration.vllm.merged_blend_worker.MergedBlendWorker"
        )
    llm = LLM(
        model=args.model,
        tensor_parallel_size=args.tp,
        dtype="bfloat16",
        quantization="ascend" if args.mla else None,
        trust_remote_code=True,
        enforce_eager=True,
        async_scheduling=False,
        enable_prefix_caching=False,
        enable_chunked_prefill=True,
        max_num_seqs=1,
        max_model_len=16384,
        max_num_batched_tokens=16384,
        disable_log_stats=False,
        kv_transfer_config=connector_config(args.arm, args.port, args.mla),
        **worker_options,
    )
    warm = SamplingParams(
        temperature=0,
        max_tokens=1,
        extra_args={"kv_transfer_params": {"lmcache.skip_load": True}},
    )
    qa = SamplingParams(temperature=0, max_tokens=32)
    llm.generate("Warm up.", warm, use_tqdm=False)

    run_id = time_ns()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / f"{args.arm}.jsonl").open("w", encoding="utf-8") as output:
        for index, row in enumerate(rows):
            prompt, prewarm, order = encode_question(tokenizer, row, index)
            salt = f"{run_id}-{index}"
            if args.arm != "A":
                for ids in prewarm:
                    llm.generate(
                        {"prompt_token_ids": ids, "cache_salt": salt},
                        warm,
                        use_tqdm=False,
                    )
            result = llm.generate(
                {"prompt_token_ids": prompt, "cache_salt": salt}, qa, use_tqdm=False
            )[0]
            answer = result.outputs[0].text
            record = {
                "index": index,
                "arm": args.arm,
                "request_id": result.request_id,
                "model": args.model,
                "tp": args.tp,
                "recompute_ratio": RECOMPUTE_RATIOS.get(args.arm),
                "prompt_sha256": hashlib.sha256(
                    json.dumps(prompt).encode()
                ).hexdigest(),
                "prompt_tokens": len(prompt),
                "prewarm_order": order if args.arm != "A" else [],
                "engine_cached_tokens": result.num_cached_tokens,
                "engine_ttft_ms": result.metrics.first_token_latency * 1000,
                "answer_raw": answer,
                "answer_parsed": parse_generation(answer),
                "gold": row["answers"],
                "f1": max(
                    compute_f1(answer, gold, tokenizer) for gold in row["answers"]
                ),
            }
            output.write(json.dumps(record, ensure_ascii=False) + "\n")


def blend_hits(log_path):
    hits = {}
    decoder = json.JSONDecoder()
    with log_path.open(encoding="utf-8") as log:
        for line in log:
            _, marker, payload = line.partition("MP_BLEND_EVENT ")
            if marker:
                event, _ = decoder.raw_decode(payload)
                if event["event"] == "lookup":
                    request_id = event["request_id"].split("-", 1)[0]
                    hits[request_id] = (
                        event["prefix_coverage_tokens"],
                        sum(end - start for start, end in event["planned_segments"]),
                    )
    return hits


def summarize(output_dir):
    print(
        "| Arm | Prefix hit | Non-prefix hit | Total coverage | Mean F1 | "
        "Mean TTFT (ms) | P95 TTFT (ms) |"
    )
    print("|---|---:|---:|---:|---:|---:|---:|")
    for arm in ARMS:
        results = output_dir / f"{arm}.jsonl"
        rows = [
            json.loads(line)
            for line in results.read_text(encoding="utf-8").splitlines()
        ]
        prefix = non_prefix = 0
        if arm == "B":
            prefix = sum(row["engine_cached_tokens"] for row in rows)
        elif arm in RECOMPUTE_RATIOS:
            hits = blend_hits(output_dir / f"{arm}.log")
            for row in rows:
                pre, non = hits.get(row["request_id"], (0, 0))
                prefix += pre
                non_prefix += non
        total = sum(row["prompt_tokens"] for row in rows)
        ttft = [row["engine_ttft_ms"] for row in rows]
        f1 = mean(row["f1"] for row in rows)
        print(
            f"| {arm} | {prefix / total:.2%} | {non_prefix / total:.2%} | "
            f"{(prefix + non_prefix) / total:.2%} | {f1:.4f} | "
            f"{mean(ttft):.2f} | {np.percentile(ttft, 95):.2f} |"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="command", required=True)
    run_parser = subcommands.add_parser("run", help="Run one benchmark arm")
    run_parser.add_argument("arm", choices=ARMS)
    run_parser.add_argument("--model", required=True)
    run_parser.add_argument("--dataset", type=Path, required=True)
    run_parser.add_argument("--tp", type=int, default=1)
    run_parser.add_argument("--limit", type=int, default=150)
    run_parser.add_argument("--port", type=int, default=25661)
    run_parser.add_argument("--output-dir", type=Path, required=True)
    run_parser.add_argument(
        "--mla", action="store_true", help="Use DeepSeek V3.1 Ascend W8A8 settings"
    )
    summary_parser = subcommands.add_parser("summary", help="Print the four-arm table")
    summary_parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "run":
        run(args)
    else:
        summarize(args.output_dir)


if __name__ == "__main__":
    main()
