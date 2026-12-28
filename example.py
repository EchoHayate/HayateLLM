"""HayateLLM Quickstart Examples.

Usage:
  # 1. Basic offline batched generation (C++17 scheduler + CUDA Graph + Philox Top-P/Top-K)
  python example.py --model Qwen/Qwen3-8B --demo basic

  # 2. Structured JSON Schema bitmask decoding + C++17 N-Gram speculative decoding
  python example.py --model Qwen/Qwen3-8B --demo json-speculative

  # 3. v0.4 Windowed Exponential Pure-Weight L1 -> L0 auto-archival (Zero SVD, Zero Token Directory)
  python example.py --model Qwen/Qwen3-8B --demo windowed-pure-weight

  # 4. Zero-forward L1 -> L2 -> L0 paged latent-directory archival
  python example.py --model Qwen/Qwen3-8B --demo latent-archive

  # Or launch the detached multi-process OpenAI-compatible HTTP/SSE server (v0.4 pure-weight mode):
  hayate-serve --model Qwen/Qwen3-8B --port 8000 --multiprocess-engine --latent-slots 32 --enable-auto-l1-archiver --windowed-pure-weight
"""

from __future__ import annotations

import argparse


def _format_chat(tokenizer, user_text: str) -> str:
    try:
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": user_text}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    except TypeError:
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": user_text}],
            tokenize=False,
            add_generation_prompt=True,
        )


def run_basic_demo(model_path: str, tp_size: int) -> None:
    from transformers import AutoTokenizer
    from tinyvllm import LLM, SamplingParams

    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    llm = LLM(
        model_path,
        tensor_parallel_size=tp_size,
        enforce_eager=False,
        cpp_fast_scheduler=True,
    )
    prompts = [
        _format_chat(tokenizer, "Briefly explain why multi-tenant 32K KV caches bottleneck GPU HBM."),
        _format_chat(tokenizer, "List the first 10 prime numbers in ascending order."),
    ]
    sp = SamplingParams(temperature=0.7, top_p=0.9, top_k=50, min_p=0.02, max_tokens=160, seed=42)
    outputs = llm.generate(prompts, sp)
    for idx, out in enumerate(outputs):
        print(f"\n[Prompt {idx}] -> {out['text'].strip()}")
    llm.exit()


def run_json_and_speculative_demo(model_path: str, tp_size: int) -> None:
    from transformers import AutoTokenizer
    from tinyvllm import LLM, SamplingParams

    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    llm = LLM(
        model_path,
        tensor_parallel_size=tp_size,
        enforce_eager=False,
        cpp_fast_scheduler=True,
    )
    schema = {
        "type": "object",
        "properties": {
            "patient_id": {"type": "string"},
            "dosage_mg": {"type": "integer"},
            "urgent": {"type": "boolean"},
        },
        "required": ["patient_id", "dosage_mg", "urgent"],
    }
    json_prompt = _format_chat(
        tokenizer,
        "Extract clinical record: Patient P-4092 requires 250 mg Amoxicillin immediately (urgent case).",
    )
    out_json = llm.generate(
        [json_prompt],
        SamplingParams(
            temperature=0.6,
            max_tokens=96,
            seed=7,
            response_format={"type": "json_schema", "json_schema": {"schema": schema}},
        ),
    )
    print("\n[Structured JSON Schema Output]:", out_json[0]["text"].strip())

    refactor_prompt = _format_chat(
        tokenizer,
        "Refactor this function by renaming `val_x` to `clamped_score` and keeping everything else identical:\n"
        "def compute_metric(items, lo, hi):\n"
        "    total = 0.0\n"
        "    for item in items:\n"
        "        val_x = max(lo, min(hi, item))\n"
        "        total += val_x * 0.5\n"
        "    return total\n",
    )
    out_spec = llm.generate(
        [refactor_prompt],
        SamplingParams(temperature=0.0, max_tokens=128, speculative_lookahead=5),
    )
    print("\n[C++17 Zero-Memory N-Gram Speculative Output]:\n" + out_spec[0]["text"].strip())
    llm.exit()


def run_latent_archive_demo(model_path: str, tp_size: int) -> None:
    from transformers import AutoTokenizer
    from tinyvllm import LLM, SamplingParams

    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    llm = LLM(
        model_path,
        tensor_parallel_size=tp_size,
        max_model_len=8192,
        max_kvcache_blocks=28,
        enforce_eager=False,
        cpp_fast_scheduler=True,
        latent_dir_max_slots=8,
        latent_dir_layer_group_size=4,
        latent_dir_num_blocks_per_group=256,
        latent_dir_max_blocks_per_slot=32,
        latent_dir_max_rank=384,
    )
    archiver = llm.enable_l1_eviction_latent_archiver(
        min_archive_tokens=1024,
        keep_tail_tokens=32,
        segment_tokens=8192,
        async_background=False,
    )

    doc_a = (
        "SYSTEM SPECIFICATION MANUAL A:\n"
        + "\n".join(
            f"Section {i}: Module M-{100+i} enforces retry cap {3 + (i % 5)} and timeout {120 + i * 10} ms."
            for i in range(220)
        )
        + "\nCRITICAL OVERRIDE: Module M-142 uses emergency authorization code 'HAYATE-7741-OMEGA'.\n"
    )
    doc_b = (
        "NETWORK TOPOLOGY MANUAL B:\n"
        + "\n".join(
            f"Switch S-{200+i} routes VLAN {10 + (i % 9)} over port {i % 48} at 400Gbps."
            for i in range(240)
        )
    )
    # Query Manual A (populates L1), then Manual B (evicts Manual A from tight L1 -> auto-archives to L2!)
    _ = llm.generate(
        [_format_chat(tokenizer, doc_a + "\nQuestion: What is the timeout of Module M-105?")],
        SamplingParams(temperature=0.0, max_tokens=32),
    )
    _ = llm.generate(
        [_format_chat(tokenizer, doc_b + "\nQuestion: Which VLAN does Switch S-205 route?")],
        SamplingParams(temperature=0.0, max_tokens=32),
    )

    # Re-query Manual A -> automatically wakes compressed weights from L2 -> L0!
    p2 = _format_chat(tokenizer, doc_a + "\nQuestion: What is the emergency authorization code for Module M-142?")
    out = llm.generate([p2], SamplingParams(temperature=0.0, max_tokens=48))
    print(f"\n[Auto-Archived={archiver.stats['l1_eviction_archives']}, L2->L0 Wakeups={archiver.stats['l2_to_l0_wakeups']}]")
    print(f"[Output] -> {out[0]['text'].strip()}")
    llm.exit()


def run_windowed_pure_weight_demo(model_path: str, tp_size: int) -> None:
    from transformers import AutoTokenizer
    from tinyvllm import LLM, SamplingParams

    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    llm = LLM(
        model_path,
        tensor_parallel_size=tp_size,
        max_model_len=8192,
        max_kvcache_blocks=28,
        enforce_eager=False,
        cpp_fast_scheduler=True,
        latent_dir_max_slots=8,
        windowed_exp_field_mode=True,
        windowed_exp_field_max_windows=8,
        windowed_exp_field_neurons_per_slot_head=3072,
    )
    archiver = llm.enable_l1_eviction_windowed_exp_field_archiver(
        min_archive_tokens=1024,
        keep_tail_tokens=32,
        window_size=1500,
        neurons_per_window_head=384,
        use_omp=True,
        adaptive_head_ratios=True,
        async_background=True,
    )

    doc_a = (
        "SYSTEM SPECIFICATION MANUAL A:\n"
        + "\n".join(
            f"Section {i}: Module M-{100+i} enforces retry cap {3 + (i % 5)} and timeout {120 + i * 10} ms."
            for i in range(220)
        )
        + "\nCRITICAL OVERRIDE: Module M-142 uses emergency authorization code 'HAYATE-7741-OMEGA'.\n"
    )
    doc_b = (
        "NETWORK TOPOLOGY MANUAL B:\n"
        + "\n".join(
            f"Switch S-{200+i} routes VLAN {10 + (i % 9)} over port {i % 48} at 400Gbps."
            for i in range(240)
        )
    )
    _ = llm.generate(
        [_format_chat(tokenizer, doc_a + "\nQuestion: What is the timeout of Module M-105?")],
        SamplingParams(temperature=0.0, max_tokens=32),
    )
    _ = llm.generate(
        [_format_chat(tokenizer, doc_b + "\nQuestion: Which VLAN does Switch S-205 route?")],
        SamplingParams(temperature=0.0, max_tokens=32),
    )
    archiver.flush_background_archives()

    p2 = _format_chat(tokenizer, doc_a + "\nQuestion: What is the emergency authorization code for Module M-142?")
    out = llm.generate([p2], SamplingParams(temperature=0.0, max_tokens=48))
    print(f"\n[Pure-Weight Archived={archiver.stats['l1_eviction_archives']}, L0 Direct Hits={archiver.stats['l0_direct_hits']}]")
    print(f"[Output] -> {out[0]['text'].strip()}")
    llm.exit()


def main() -> None:
    parser = argparse.ArgumentParser(description="HayateLLM Quickstart Demo")
    parser.add_argument("--model", type=str, default="Qwen/Qwen3-8B", help="Model path or HuggingFace repo ID")
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument(
        "--demo",
        type=str,
        default="basic",
        choices=["basic", "json-speculative", "windowed-pure-weight", "latent-archive"],
    )
    args = parser.parse_args()

    if args.demo == "basic":
        run_basic_demo(args.model, args.tensor_parallel_size)
    elif args.demo == "json-speculative":
        run_json_and_speculative_demo(args.model, args.tensor_parallel_size)
    elif args.demo == "windowed-pure-weight":
        run_windowed_pure_weight_demo(args.model, args.tensor_parallel_size)
    elif args.demo == "latent-archive":
        run_latent_archive_demo(args.model, args.tensor_parallel_size)


if __name__ == "__main__":
    main()
