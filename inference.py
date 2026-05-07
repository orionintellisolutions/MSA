"""Minimal MSA inference example.

Loads MSA-4B with a small JSON "memory" file and answers a question.

Usage:
    python inference.py --model_path ckpt/MSA-4B --memory example_memory.json \
        --question "Who founded the company?"
"""
import argparse
import json
import os
import pathlib
import sys

import torch
import torch.multiprocessing as mp

PROJECT_ROOT = pathlib.Path(__file__).parent.resolve()
sys.path.insert(0, str(PROJECT_ROOT))

from src.msa_service import GenerateConfig, MemoryConfig, ModelConfig, MSAEngine


def load_msa_config(model_path: str) -> dict:
    with open(os.path.join(model_path, "config.json"), "r") as f:
        return json.load(f).get("msa_config", {})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_path", default="ckpt/MSA-4B")
    ap.add_argument("--memory", default="example_memory.json",
                    help="JSON list of strings, each a document")
    ap.add_argument("--question", required=True)
    ap.add_argument("--max_tokens", type=int, default=256)
    ap.add_argument("--block_size", type=int, default=2048)
    ap.add_argument("--max_chunk_per_block", type=int, default=16 * 1024)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--top_p", type=float, default=0.9)
    args = ap.parse_args()

    msa_cfg = load_msa_config(args.model_path)

    model_cfg = ModelConfig(
        model_path=args.model_path,
        doc_top_k=msa_cfg.get("doc_top_k", 16),
        pooling_kernel_size=msa_cfg.get("pooling_kernel_size", 64),
        router_layer_idx=msa_cfg.get("router_layer_idx", "all"),
    )
    gen_cfg = GenerateConfig(
        devices=list(range(torch.cuda.device_count())),
        template="QWEN3_TEMPLATE",
        max_generate_tokens=args.max_tokens,
        max_seq_len=0,
        max_query_seq_len=0,
        max_batch_size=1,
        top_p=args.top_p,
        temperature=args.temperature,
        qa_mode=True,
    )
    mem_cfg = MemoryConfig(
        block_size=args.block_size,
        pooling_kernel_size=msa_cfg.get("pooling_kernel_size", 64),
        slice_chunk_size=args.max_chunk_per_block,
        memory_file_path=args.memory,
    )

    with MSAEngine(gen_cfg, model_cfg, mem_cfg) as engine:
        texts, _, _ = engine.generate([args.question], require_recall_topk=True)
        response = texts[0].replace("<|endoftext|>", "")
        print("\n=== RAW RESPONSE ===\n")
        print(response)
        if "The answer to the question is:" in response:
            answer = response.split("The answer to the question is:")[-1]
            answer = answer.split("<|im_end|>")[0].strip()
            print("\n=== ANSWER ===\n")
            print(answer)


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    main()
