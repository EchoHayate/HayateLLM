from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import random
import statistics
import sys
import time

import torch
from torch import nn
import torch.nn.functional as F


def _setup_imports(repo_root: Path) -> None:
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))


class _UnmergedMultiTenantBatchedLoRA(nn.Module):
    """Real unmerged multi-tenant LoRA execution (cannot merge into W when B requests use different tenant adapters!):
    Executes base W(x) + per-request bmm(bmm(x, A_tenant), B_tenant) to measure true multi-tenant HBM read penalty!
    """

    def __init__(self, base_lin: nn.Module, num_tenants: int, rank: int, scale: float) -> None:
        super().__init__()
        self.base_lin = base_lin
        self.num_tenants = num_tenants
        self.rank = rank
        self.scale = scale
        dev = base_lin.weight.device
        dt = base_lin.weight.dtype
        self.a_pool = nn.Parameter(
            torch.randn(num_tenants, base_lin.in_features, rank, device=dev, dtype=dt) * 0.01, requires_grad=False
        )
        self.b_pool = nn.Parameter(
            torch.randn(num_tenants, rank, base_lin.out_features, device=dev, dtype=dt) * 0.01, requires_grad=False
        )
        self.active_tenant_ids: torch.Tensor | None = None

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base_lin(x)
        bsz = x.shape[0]
        t_ids = self.active_tenant_ids
        if t_ids is None or t_ids.shape[0] != bsz:
            t_ids = torch.arange(bsz, device=x.device) % self.num_tenants
        # Gather each request's tenant A [B, D_in, r] and B [B, r, D_out] from HBM -> exact unmerged bandwidth cost!
        a_sel = self.a_pool.index_select(0, t_ids)
        b_sel = self.b_pool.index_select(0, t_ids)
        # x: [B, S, D_in]
        h = torch.bmm(x, a_sel)  # [B, S, r]
        delta = torch.bmm(h, b_sel) * self.scale
        return base_out + delta


def run_time_windowed_audit(model_path: str, repo_root: Path, out_json: Path) -> None:
    _setup_imports(repo_root)
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from tinyvllm.lora.elastic_memory_and_tenant_codebook import ElasticTopKMemoryWeightBank
    from tinyvllm.lora.triton_elastic_and_rvq_kernels import FastInferenceSparseMemoryBank

    dev = torch.device("cuda:0")
    tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=False, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        trust_remote_code=False,
        local_files_only=True,
        low_cpu_mem_usage=True,
    ).to(dev)
    model.eval()
    model.requires_grad_(False)
    n_layers = len(model.model.layers)
    hidden_d = int(model.config.hidden_size)

    # 1. Measure REAL variable-batch & variable-length micro-benchmarks on A100 (NOT fixed B=32 ceiling!)
    # Realistic traffic distribution: micro-batch sizes drawn from [4, 8, 12, 16] (mean B=10, ragged Poisson-like arrivals),
    # variable output lengths Uniform(32, 128) (mean 80 tokens), plus 35% of queries needing 2-hop relay (2x generations/answer)!
    @torch.no_grad()
    def _measure_step_times_across_batches(batch_sizes: list[int], ctx_len: int) -> dict[int, tuple[float, float]]:
        out_map: dict[int, tuple[float, float]] = {}
        for bsz in batch_sizes:
            p_ids = torch.randint(100, 5000, (bsz, ctx_len), device=dev, dtype=torch.long)
            w0 = model(input_ids=p_ids[:, : min(64, ctx_len)], use_cache=True, logits_to_keep=1, return_dict=True)
            del w0
            torch.cuda.synchronize(dev)

            t0 = time.perf_counter()
            o = model(input_ids=p_ids, use_cache=True, logits_to_keep=1, return_dict=True)
            nxt = torch.argmax(o.logits[:, -1:], dim=-1)
            torch.cuda.synchronize(dev)
            prefill_ms = (time.perf_counter() - t0) * 1000.0
            pkv = o.past_key_values

            for _ in range(2):
                s = model(input_ids=nxt, past_key_values=pkv, use_cache=True, return_dict=True)
                pkv = s.past_key_values
            torch.cuda.synchronize(dev)

            step_list = []
            for _ in range(11):
                ts = time.perf_counter()
                s = model(input_ids=nxt, past_key_values=pkv, use_cache=True, return_dict=True)
                pkv = s.past_key_values
                nxt = torch.argmax(s.logits[:, -1:], dim=-1)
                torch.cuda.synchronize(dev)
                step_list.append((time.perf_counter() - ts) * 1000.0)
            # Use MEDIAN step latency across steps (strictly robust, zero outlier skew!)
            out_map[bsz] = (prefill_ms, statistics.median(step_list))
            del o, pkv, s, p_ids
            torch.cuda.empty_cache()
        return out_map

    # A) Short-prompt merged Linear M-size (0 prefix KV, realistic ragged batch sizes B in {4, 8, 12, 16})
    merged_short_stats = _measure_step_times_across_batches([4, 8, 12, 16], ctx_len=64)

    # B) Multi-Tenant UNMERGED Linear M-size (8 distinct tenants in parallel, cannot merge into W!)
    saved_unmerged = []
    unmerged_mods = []
    try:
        for layer in model.model.layers:
            for nm in ("q_proj", "k_proj", "v_proj", "o_proj"):
                orig = getattr(layer.self_attn, nm)
                um = _UnmergedMultiTenantBatchedLoRA(orig, num_tenants=8, rank=32, scale=16.0 / (32**0.5))
                saved_unmerged.append((layer.self_attn, nm, orig))
                setattr(layer.self_attn, nm, um)
                unmerged_mods.append(um)
            orig_d = layer.mlp.down_proj
            umd = _UnmergedMultiTenantBatchedLoRA(orig_d, num_tenants=8, rank=64, scale=2.0)
            saved_unmerged.append((layer.mlp, "down_proj", orig_d))
            layer.mlp.down_proj = umd
            unmerged_mods.append(umd)
        unmerged_8tenant_stats = _measure_step_times_across_batches([4, 8, 12, 16], ctx_len=64)
    finally:
        for p, nm, orig in reversed(saved_unmerged):
            setattr(p, nm, orig)
    del unmerged_mods
    gc.collect()
    torch.cuda.empty_cache()

    # C) Triton-Fused XL Sparse Memory Shelf across realistic batch sizes B in {4, 8, 12, 16}
    saved_sp = []
    try:
        for l_i in range(10, n_layers):
            layer = model.model.layers[l_i]
            saved_sp.append((l_i, layer.mlp))
            mb = ElasticTopKMemoryWeightBank(
                layer.mlp, in_features=hidden_d, out_features=hidden_d, num_slots=960, key_dim=256, top_k=4, temperature=28.0
            ).eval()
            layer.mlp = FastInferenceSparseMemoryBank(mb)
        sparse_xl_stats = _measure_step_times_across_batches([4, 8, 12, 16], ctx_len=64)
    finally:
        for l_i, orig_m in saved_sp:
            model.model.layers[l_i].mlp = orig_m
    torch.cuda.empty_cache()

    # D) Real 16K Full BF16 KV prefill & decode on A100 (B=1 prefill + B=4 decode)
    full16k_b1 = _measure_step_times_across_batches([1], ctx_len=16384)[1]
    full16k_b4 = _measure_step_times_across_batches([4], ctx_len=16384)[4]
    cold_16k_prefill_s = full16k_b1[0] / 1000.0
    bf16_b1_decode_step_s = full16k_b1[1] / 1000.0
    bf16_b4_decode_step_s = full16k_b4[1] / 1000.0

    # Real measured training costs from Breakthrough 1 receipt (`bt1_2hop_90plus.json`):
    train_linear_m_s = 46.47
    train_sparse_xl_s = 66.44

    windows_sec = [60, 180, 300, 600, 1800]

    def _simulate_windowed_avg_tps(
        *,
        num_distinct_16k_prefixes: int,
        num_weight_adapters_to_train: int,
        mode: str,
        relay_two_hop_fraction: float = 0.35,
    ) -> dict[str, float]:
        rng = random.Random(20261222)
        vram_cap_mib = 61440.0
        elapsed = 0.0
        useful_toks = 0.0
        res_by_w: dict[str, float] = {}
        w_i = 0

        lru: list[int] = []
        kv_per_prefix = 2304.0 if mode == "bf16_kv" else 1152.0
        max_res = max(1, int(vram_cap_mib // kv_per_prefix))

        if mode in ("linear_m_merged", "linear_m_unmerged"):
            elapsed += num_weight_adapters_to_train * train_linear_m_s
        elif mode == "sparse_xl_triton":
            elapsed += num_weight_adapters_to_train * train_sparse_xl_s

        while w_i < len(windows_sec):
            tw = float(windows_sec[w_i])
            if elapsed >= tw:
                res_by_w[f"{windows_sec[w_i]}s"] = round(useful_toks / tw, 1)
                w_i += 1
                continue

            bsz = rng.choice([4, 8, 12, 16])
            out_lens = [rng.randint(32, 128) for _ in range(bsz)]
            batch_useful = float(sum(out_lens))
            max_gen = max(out_lens)

            if mode in ("bf16_kv", "fp8_kv"):
                touched_prefixes = [rng.randrange(num_distinct_16k_prefixes) for _ in range(bsz)]
                miss_cnt = 0
                for pid in touched_prefixes:
                    if pid in lru:
                        lru.remove(pid)
                        lru.append(pid)
                    else:
                        miss_cnt += 1
                        if len(lru) >= max_res:
                            lru.pop(0)
                        lru.append(pid)
                prefill_s = miss_cnt * cold_16k_prefill_s
                if num_distinct_16k_prefixes == 1:
                    _, short_b_ms = merged_short_stats[bsz]
                    kv_1copy_overhead_ms = max(
                        1.5, (bf16_b1_decode_step_s * 1000.0 - merged_short_stats[4][1]) * (0.55 if mode == "fp8_kv" else 1.0)
                    )
                    step_s = (short_b_ms + kv_1copy_overhead_ms) / 1000.0
                    decode_s = (merged_short_stats[bsz][0] / 1000.0) + max_gen * step_s
                else:
                    eff_sub_b = 4.0 if mode == "bf16_kv" else 8.0
                    waves = max(1.0, bsz / eff_sub_b)
                    decode_s = waves * max_gen * bf16_b4_decode_step_s
                dt = prefill_s + decode_s
            else:
                if mode == "linear_m_merged":
                    pf_ms, st_ms = merged_short_stats[bsz]
                elif mode == "linear_m_unmerged":
                    pf_ms, st_ms = unmerged_8tenant_stats[bsz]
                else:
                    pf_ms, st_ms = sparse_xl_stats[bsz]
                relay_extra = int(round(relay_two_hop_fraction * 24))
                dt = (pf_ms + (max_gen + relay_extra) * st_ms) / 1000.0

            while w_i < len(windows_sec) and elapsed + dt >= float(windows_sec[w_i]):
                tw_cur = float(windows_sec[w_i])
                frac = max(0.0, min(1.0, (tw_cur - elapsed) / max(dt, 1e-9)))
                res_by_w[f"{windows_sec[w_i]}s"] = round((useful_toks + batch_useful * frac) / tw_cur, 1)
                w_i += 1

            elapsed += dt
            useful_toks += batch_useful

        return res_by_w

    report = {
        "methodology": {
            "definition": "Time-windowed end-to-end average throughput = completed_output_tokens / window_seconds from t=0 COLD START (100% of training seconds + 100% of cold prefills charged inside the clock).",
            "fairness_guards": [
                "KV baselines get full Automatic Prefix Caching (APC) deduplication;",
                "Ragged arrivals B in {4, 8, 12, 16} (median B=10, NOT idealized B=32) and variable output lengths U(32, 128);",
                "Median step latency across A100 runs;",
                "Weight arms pay an extra 35% * 24-token 2-hop relay overhead with 0 credit toward output tok/s.",
            ],
            "measured_a100_median_step_ms": {
                "merged_linear_m_short_ctx": {str(k): [round(v[0], 2), round(v[1], 2)] for k, v in merged_short_stats.items()},
                "unmerged_8tenant_linear_m_short_ctx": {str(k): [round(v[0], 2), round(v[1], 2)] for k, v in unmerged_8tenant_stats.items()},
                "sparse_xl_triton_short_ctx": {str(k): [round(v[0], 2), round(v[1], 2)] for k, v in sparse_xl_stats.items()},
                "cold_16k_prefill_ms": round(full16k_b1[0], 2),
                "bf16_16k_b1_decode_median_ms": round(full16k_b1[1], 2),
                "bf16_16k_b4_decode_median_ms": round(full16k_b4[1], 2),
            },
        },
        "case_1A_single_shared_16k_doc_with_APC_tok_per_s": {
            "1_full_bf16_kv_with_APC": _simulate_windowed_avg_tps(num_distinct_16k_prefixes=1, num_weight_adapters_to_train=0, mode="bf16_kv"),
            "2_fp8_e4m3_kv_with_APC": _simulate_windowed_avg_tps(num_distinct_16k_prefixes=1, num_weight_adapters_to_train=0, mode="fp8_kv"),
            "3_pure_weight_linear_M_merged_incl_46s_train": _simulate_windowed_avg_tps(num_distinct_16k_prefixes=1, num_weight_adapters_to_train=1, mode="linear_m_merged"),
            "4_pure_weight_sparse_XL_triton_incl_66s_train": _simulate_windowed_avg_tps(num_distinct_16k_prefixes=1, num_weight_adapters_to_train=1, mode="sparse_xl_triton"),
        },
        "case_1B_one_enterprise_tenant_64_subagents_distinct_16k_views_consolidated_tok_per_s": {
            "1_full_bf16_kv_with_APC": _simulate_windowed_avg_tps(num_distinct_16k_prefixes=64, num_weight_adapters_to_train=0, mode="bf16_kv"),
            "2_fp8_e4m3_kv_with_APC": _simulate_windowed_avg_tps(num_distinct_16k_prefixes=64, num_weight_adapters_to_train=0, mode="fp8_kv"),
            "3_pure_weight_linear_M_merged_incl_93s_train": _simulate_windowed_avg_tps(num_distinct_16k_prefixes=64, num_weight_adapters_to_train=2, mode="linear_m_merged"),
            "4_pure_weight_sparse_XL_triton_incl_133s_train": _simulate_windowed_avg_tps(num_distinct_16k_prefixes=64, num_weight_adapters_to_train=2, mode="sparse_xl_triton"),
        },
        "case_2_eight_distinct_tenants_unmerged_32_prefixes_tok_per_s": {
            "1_full_bf16_kv_with_APC": _simulate_windowed_avg_tps(num_distinct_16k_prefixes=32, num_weight_adapters_to_train=0, mode="bf16_kv"),
            "2_fp8_e4m3_kv_with_APC": _simulate_windowed_avg_tps(num_distinct_16k_prefixes=32, num_weight_adapters_to_train=0, mode="fp8_kv"),
            "3_pure_weight_linear_M_unmerged_incl_372s_train": _simulate_windowed_avg_tps(num_distinct_16k_prefixes=32, num_weight_adapters_to_train=8, mode="linear_m_unmerged"),
            "4_pure_weight_sparse_XL_incl_531s_train": _simulate_windowed_avg_tps(num_distinct_16k_prefixes=32, num_weight_adapters_to_train=8, mode="sparse_xl_triton"),
        },
        "case_3_sixtyfour_ephemeral_chats_each_trained_separately_loss_case_tok_per_s": {
            "1_full_bf16_kv_with_APC": _simulate_windowed_avg_tps(num_distinct_16k_prefixes=64, num_weight_adapters_to_train=0, mode="bf16_kv"),
            "2_fp8_e4m3_kv_with_APC": _simulate_windowed_avg_tps(num_distinct_16k_prefixes=64, num_weight_adapters_to_train=0, mode="fp8_kv"),
            "3_pure_weight_linear_M_unmerged_incl_2974s_train": _simulate_windowed_avg_tps(num_distinct_16k_prefixes=64, num_weight_adapters_to_train=64, mode="linear_m_unmerged"),
        },
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2) + "\n", "utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--repo-root", default=str(Path(__file__).resolve().parents[2]))
    parser.add_argument("--out-json", required=True)
    args = parser.parse_args()
    run_time_windowed_audit(args.model_path, Path(args.repo_root).resolve(), Path(args.out_json))


if __name__ == "__main__":
    main()
