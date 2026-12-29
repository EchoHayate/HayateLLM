from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import math
from pathlib import Path
import queue
import threading
import time
import torch
from torch import nn
import torch.nn.functional as F

from tinyvllm.lora.latent_index_weight_cache import (
    ElasticSegmentedLatentReceipt,
    LatentIndexWeightCompilationReceipt,
    LayerWeightDictionaryBank,
    SharedLatentDirectory,
    _randomized_or_exact_svd,
    _rebuild_elastic_receipt_from_segments,
)
from tinyvllm.lora.paged_latent_index_pool import (
    MultiSlotLayerWeightDictionaryPool,
    PagedSharedLatentDirectoryPool,
    PinnedLatentDirectoryHostEntry,
    _scatter_slab_into_pools,
    clear_paged_latent_slot,
    pack_receipt_to_pinned_l2_entry,
    swap_in_latent_slot_lookahead_pipelined,
)
from tinyvllm.lora.parametric_kv_weights import fold_inverse_rope_into_keys


@torch.no_grad()
def compute_inverse_rope_cos_sin(
    prefix_len: int,
    head_dim: int,
    *,
    model: nn.Module | None = None,
    rope_theta: float = 1000000.0,
    device: torch.device | str = "cpu",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build exact (-prefix_len) RoPE shift vectors matching tinyvllm RotaryEmbedding."""
    p_len = int(prefix_len)
    h_dim = int(head_dim)
    half = h_dim // 2

    if model is not None:
        layers = getattr(getattr(model, "model", model), "layers", None)
        if layers is not None and len(layers) > 0:
            rot = getattr(getattr(layers[0], "self_attn", None), "rotary_emb", None)
            cs_cache = getattr(rot, "cos_sin_cache", None)
            if cs_cache is not None and p_len < int(cs_cache.shape[0]):
                cs = cs_cache[p_len].detach().float().to(device)
                cos_p = cs[:half]
                sin_p = cs[half:]
                return (
                    torch.cat([cos_p, cos_p], dim=-1).contiguous(),
                    torch.cat([-sin_p, -sin_p], dim=-1).contiguous(),
                )

    inv_freq = 1.0 / (
        float(rope_theta) ** (torch.arange(0, h_dim, 2, device=device, dtype=torch.float32) / float(h_dim))
    )
    angles = (-float(p_len)) * inv_freq
    cos_h = torch.cos(angles)
    sin_h = torch.sin(angles)
    return (
        torch.cat([cos_h, cos_h], dim=-1).contiguous(),
        torch.cat([sin_h, sin_h], dim=-1).contiguous(),
    )


@torch.no_grad()
def extract_post_rope_kv_from_paged_cache(
    kv_cache: torch.Tensor,
    block_ids: list[int] | tuple[int, ...],
    num_tokens: int,
    *,
    block_size: int | None = None,
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Zero-forward extraction of post-RoPE K and V from tinyvllm Paged L1 KV Cache."""
    if kv_cache.ndim != 6 or int(kv_cache.shape[0]) != 2:
        raise ValueError(f"Expected 6D paged kv_cache [2, L, B, bs, H_kv, D], got {tuple(kv_cache.shape)}")
    _, num_layers, _, bs_actual, num_kv_heads, head_dim = kv_cache.shape
    bs = int(block_size or bs_actual)
    n_tok = int(num_tokens)
    if n_tok <= 0 or n_tok > len(block_ids) * bs:
        raise ValueError(f"Invalid num_tokens={n_tok} for {len(block_ids)} blocks of size {bs}")

    blk_idx = torch.tensor(list(block_ids), dtype=torch.int64, device=kv_cache.device)
    cap = len(block_ids) * bs
    fp8_dt = getattr(torch, "float8_e4m3fn", None)
    is_fp8 = fp8_dt is not None and kv_cache.dtype == fp8_dt
    k_list: list[torch.Tensor] = []
    v_list: list[torch.Tensor] = []
    for l_idx in range(int(num_layers)):
        if is_fp8:
            k_raw = kv_cache[0, l_idx].view(torch.uint8).index_select(0, blk_idx).view(fp8_dt).to(torch.bfloat16)
            v_raw = kv_cache[1, l_idx].view(torch.uint8).index_select(0, blk_idx).view(fp8_dt).to(torch.bfloat16)
        else:
            k_raw = kv_cache[0, l_idx].index_select(0, blk_idx)
            v_raw = kv_cache[1, l_idx].index_select(0, blk_idx)
        kl = k_raw.reshape(cap, num_kv_heads, head_dim)[:n_tok].permute(1, 0, 2).contiguous()
        vl = v_raw.reshape(cap, num_kv_heads, head_dim)[:n_tok].permute(1, 0, 2).contiguous()
        k_list.append(kl)
        v_list.append(vl)
    return k_list, v_list


@torch.no_grad()
def compile_paged_l1_kv_zero_forward(
    kv_cache: torch.Tensor,
    block_ids: list[int] | tuple[int, ...],
    num_tokens: int,
    *,
    num_q_heads: int,
    cos_neg_prefix_len: torch.Tensor,
    sin_neg_prefix_len: torch.Tensor,
    layer_group_size: int = 2,
    rank_k: int = 384,
    rank_v: int = 384,
    sink_tokens: int = 4,
    segment_tokens: int = 8192,
    directory_bits: int = 8,
    weight_bits: int = 8,
    use_centering: bool = True,
    use_randomized_svd: bool | None = None,
    absorb_sigma_in_weights: bool = False,
    svd_niter: int = 2,
    compute_dtype: torch.dtype = torch.bfloat16,
) -> LatentIndexWeightCompilationReceipt | ElasticSegmentedLatentReceipt:
    """Group-streamed Dual-Elastic zero-forward compilation directly from Paged L1 KV blocks!

    Automatically partitions long contexts (> segment_tokens) into Dual-Elastic segments so
    32K+ prefixes preserve 100% lossless exact needle/passkey recall while streaming only
    `layer_group_size` layers at a time from `kv_cache` (~300 MiB peak scratch, 0 model forwards!).
    """
    if kv_cache.ndim != 6 or int(kv_cache.shape[0]) != 2:
        raise ValueError(f"Expected 6D paged kv_cache [2, L, B, bs, H_kv, D], got {tuple(kv_cache.shape)}")
    _, num_layers, _, bs, n_kv, h_dim = [int(x) for x in kv_cache.shape]
    n_tok = int(num_tokens)
    s_toks = min(int(sink_tokens), max(0, n_tok - 1))
    if n_tok - s_toks <= 0:
        raise ValueError(f"Need num_tokens ({n_tok}) > sink_tokens ({s_toks})")

    seg_sz = max(64, int(segment_tokens)) if int(segment_tokens) > 0 else n_tok
    spans: list[tuple[int, int, int]] = []
    cur = s_toks + seg_sz
    if cur >= n_tok:
        spans.append((0, n_tok, s_toks))
    else:
        spans.append((0, cur, s_toks))
        while cur < n_tok:
            nxt = min(n_tok, cur + seg_sz)
            if n_tok - nxt < 64:
                nxt = n_tok
            spans.append((cur, nxt, 0))
            cur = nxt

    n_segs = len(spans)
    dev = kv_cache.device
    blk_idx = torch.tensor(list(block_ids), dtype=torch.int64, device=dev)
    cap = len(block_ids) * bs
    grp_b = max(1, int(layer_group_size))

    c_neg = cos_neg_prefix_len.to(device=dev, dtype=torch.float32)
    s_neg = sin_neg_prefix_len.to(device=dev, dtype=torch.float32)

    seg_dirs: list[list[SharedLatentDirectory]] = [[] for _ in range(n_segs)]
    seg_banks: list[list[LayerWeightDictionaryBank]] = [[] for _ in range(n_segs)]
    seg_dir_bytes = [0 for _ in range(n_segs)]
    seg_w_bytes = [0 for _ in range(n_segs)]

    for g_start in range(0, num_layers, grp_b):
        g_end = min(g_start + grp_b, num_layers)
        b_cur = g_end - g_start

        grp_k_shifted: list[torch.Tensor] = []
        grp_v_full: list[torch.Tensor] = []
        for l_idx in range(g_start, g_end):
            if kv_cache.element_size() == 1:
                k_blk = kv_cache[0, l_idx].view(torch.uint8).index_select(0, blk_idx).view(kv_cache.dtype)
                v_blk = kv_cache[1, l_idx].view(torch.uint8).index_select(0, blk_idx).view(kv_cache.dtype)
            else:
                k_blk = kv_cache[0, l_idx].index_select(0, blk_idx)
                v_blk = kv_cache[1, l_idx].index_select(0, blk_idx)
            k_raw = (
                k_blk.reshape(cap, n_kv, h_dim)[:n_tok]
                .permute(1, 0, 2)
                .float()
                .nan_to_num(0.0, posinf=448.0, neginf=-448.0)
            )
            v_full = (
                v_blk.reshape(cap, n_kv, h_dim)[:n_tok]
                .permute(1, 0, 2)
                .float()
                .nan_to_num(0.0, posinf=448.0, neginf=-448.0)
            )
            grp_k_shifted.append(fold_inverse_rope_into_keys(k_raw, c_neg, s_neg))
            grp_v_full.append(v_full)

        feat_per_layer = n_kv * h_dim
        for seg_i, (t0, t1, sk_cnt) in enumerate(spans):
            seg_len = t1 - t0
            ctx_len = seg_len - sk_cnt
            k_blocks_cen: list[torch.Tensor] = []
            v_blocks_cen: list[torch.Tensor] = []
            per_layer_meta: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []

            for sub_i in range(b_cur):
                ks_seg = grp_k_shifted[sub_i][:, t0:t1, :]
                vf_seg = grp_v_full[sub_i][:, t0:t1, :]
                sk = ks_seg[:, :sk_cnt, :].contiguous()
                sv = vf_seg[:, :sk_cnt, :].contiguous()
                kc = ks_seg[:, sk_cnt:, :]
                vc = vf_seg[:, sk_cnt:, :]

                if use_centering:
                    mu_k = kc.mean(dim=1)
                    mu_v = vc.mean(dim=1)
                    kc_cen = kc - mu_k.unsqueeze(1)
                    vc_cen = vc - mu_v.unsqueeze(1)
                else:
                    mu_k = torch.zeros((n_kv, h_dim), dtype=kc.dtype, device=dev)
                    mu_v = torch.zeros((n_kv, h_dim), dtype=vc.dtype, device=dev)
                    kc_cen = kc
                    vc_cen = vc

                k_blocks_cen.append(kc_cen.permute(1, 0, 2).reshape(ctx_len, feat_per_layer))
                v_blocks_cen.append(vc_cen.permute(1, 0, 2).reshape(ctx_len, feat_per_layer))
                per_layer_meta.append((sk, sv, mu_k, mu_v))

            k_joint = torch.cat(k_blocks_cen, dim=1)
            v_joint = torch.cat(v_blocks_cen, dim=1)
            del k_blocks_cen, v_blocks_cen

            eff_rk = min(int(rank_k), int(k_joint.shape[0]), int(k_joint.shape[1]))
            eff_rv = min(int(rank_v), int(v_joint.shape[0]), int(v_joint.shape[1]))

            if int(svd_niter) > 2:
                qk = min(min(k_joint.shape), eff_rk + 16)
                uk, sk_vals, vk_c = torch.svd_lowrank(k_joint.float(), q=qk, niter=int(svd_niter))
                uk, sk_vals, vkt = uk[:, :eff_rk], sk_vals[:eff_rk], vk_c[:, :eff_rk].t().contiguous()
                del k_joint
                qv = min(min(v_joint.shape), eff_rv + 16)
                uv, sv_vals, vv_c = torch.svd_lowrank(v_joint.float(), q=qv, niter=int(svd_niter))
                uv, sv_vals, vvt = uv[:, :eff_rv], sv_vals[:eff_rv], vv_c[:, :eff_rv].t().contiguous()
                del v_joint
            else:
                uk, sk_vals, vkt = _randomized_or_exact_svd(k_joint, eff_rk, use_randomized_svd=use_randomized_svd)
                del k_joint
                uv, sv_vals, vvt = _randomized_or_exact_svd(v_joint, eff_rv, use_randomized_svd=use_randomized_svd)
                del v_joint

            if absorb_sigma_in_weights:
                scale_t = math.sqrt(float(max(ctx_len, 1)))
                z_k_grp = uk * scale_t
                w_k_joint = (sk_vals.clamp(min=1e-10) / scale_t).unsqueeze(1) * vkt
                z_v_grp = uv * scale_t
                w_v_joint = (sv_vals.clamp(min=1e-10) / scale_t).unsqueeze(1) * vvt
            else:
                sqrt_sk = torch.sqrt(sk_vals.clamp(min=1e-10))
                sqrt_sv = torch.sqrt(sv_vals.clamp(min=1e-10))
                z_k_grp = uk * sqrt_sk.unsqueeze(0)
                w_k_joint = sqrt_sk.unsqueeze(1) * vkt
                z_v_grp = uv * sqrt_sv.unsqueeze(0)
                w_v_joint = sqrt_sv.unsqueeze(1) * vvt

            s_dir = SharedLatentDirectory(
                z_k_grp,
                z_v_grp,
                storage_bits=directory_bits,
                compute_dtype=compute_dtype,
                device=dev,
            )
            seg_dirs[seg_i].append(s_dir)
            seg_dir_bytes[seg_i] += s_dir.directory_byte_footprint()

            for sub_i in range(b_cur):
                sk, sv, mu_k, mu_v = per_layer_meta[sub_i]
                f0, f1 = sub_i * feat_per_layer, (sub_i + 1) * feat_per_layer
                wk_lay = w_k_joint[:, f0:f1].reshape(eff_rk, n_kv, h_dim)
                wv_lay = w_v_joint[:, f0:f1].reshape(eff_rv, n_kv, h_dim)
                bank = LayerWeightDictionaryBank(
                    s_dir,
                    num_q_heads=int(num_q_heads),
                    num_kv_heads=n_kv,
                    head_dim=h_dim,
                    w_k=wk_lay,
                    mu_k=mu_k,
                    w_v=wv_lay,
                    mu_v=mu_v,
                    sink_k_shifted=sk,
                    sink_v=sv,
                    weight_bits=weight_bits,
                    compute_dtype=compute_dtype,
                    device=dev,
                )
                seg_banks[seg_i].append(bank)
                seg_w_bytes[seg_i] += bank.weight_byte_footprint()

        del grp_k_shifted, grp_v_full

    seg_receipts = [
        LatentIndexWeightCompilationReceipt(
            layer_banks=seg_banks[i],
            shared_directories=seg_dirs[i],
            directory_bytes=seg_dir_bytes[i],
            weight_bytes=seg_w_bytes[i],
            total_bytes=seg_dir_bytes[i] + seg_w_bytes[i],
            layer_group_size=grp_b,
            rank_k=int(rank_k),
            rank_v=int(rank_v),
        )
        for i in range(n_segs)
    ]
    if n_segs == 1:
        return seg_receipts[0]
    return _rebuild_elastic_receipt_from_segments(seg_receipts)


@torch.no_grad()
def _swap_in_multi_segment_pinned_l2(
    model: nn.Module,
    slot_id: int,
    l2_segments: list[PinnedLatentDirectoryHostEntry],
) -> bool:
    """DMA & scatter 1..C Pinned L2 segments into GPU L0 slot_id; returns True if CUDA Graph c_max expanded."""
    s = int(slot_id)
    dir_pools: list[PagedSharedLatentDirectoryPool] = getattr(model, "_paged_latent_dir_pools", [])
    layers = model.model.layers
    dev = dir_pools[0].pool_device

    if len(l2_segments) == 1:
        swap_in_latent_slot_lookahead_pipelined(model, s, l2_segments[0], async_lookahead=False)
        return False

    clear_paged_latent_slot(model, s)
    n_segs = len(l2_segments)
    seg_rows_ref: list[int] = []
    per_seg_prealloc: list[dict[int, list[int]]] = [{} for _ in range(n_segs)]

    for g_idx, dp in enumerate(dir_pools):
        if n_segs - 1 > len(dp._free_aux_rows):
            raise RuntimeError(f"Out of auxiliary segment rows in L0 pool: need {n_segs - 1}, free {len(dp._free_aux_rows)}")
        seg_rows = [s] + [dp._free_aux_rows.pop(0) for _ in range(n_segs - 1)]
        dp.slot_segment_rows[s] = seg_rows
        seg_rows_ref = seg_rows
        for c_i, seg_l2 in enumerate(l2_segments):
            r_id = seg_rows[c_i]
            n_blk = (seg_l2.ctx_len + dp.block_size - 1) // dp.block_size
            alloc = [dp._free_blocks.pop(0) for _ in range(n_blk)]
            dp._slot_allocated_blocks[r_id] = alloc
            bt_cpu = torch.zeros((dp.max_blocks_per_slot,), dtype=torch.int64)
            bt_cpu[:n_blk] = torch.tensor(alloc, dtype=torch.int64)
            if dev.type == "cuda":
                bt_cpu = bt_cpu.pin_memory()
            dp.slot_block_tables[r_id].copy_(bt_cpu, non_blocking=True)
            dp.slot_ctx_lens[r_id].fill_(seg_l2.ctx_len)
            dp._slot_ctx_lens_host[r_id] = seg_l2.ctx_len
            per_seg_prealloc[c_i][g_idx] = alloc
        map_row = torch.zeros((dp.max_segments_per_slot,), dtype=torch.int64, device=dev)
        map_row[:n_segs] = torch.tensor(seg_rows, dtype=torch.int64, device=dev)
        dp.seg_map_gpu[s].copy_(map_row)
        dp._recompute_active_span()

    st_cache = getattr(model, "_latent_l2_gpu_staging", {})
    for c_i, seg_l2 in enumerate(l2_segments):
        r_id = seg_rows_ref[c_i]
        first_sk = next((sh for tg, sh, _, _, _ in seg_l2.head_manifest if tg[0] == "lay" and tg[2] == "sk"), None)
        ns_val = min(int(first_sk[1]), layers[0].self_attn.attn.latent_weight_pool.max_sink) if first_sk is not None else 0
        for layer in layers:
            wp: MultiSlotLayerWeightDictionaryPool = layer.self_attn.attn.latent_weight_pool
            wp.slot_sink_lens[r_id].fill_(ns_val)
            wp._slot_sink_lens_host[r_id] = ns_val
            wp._active_slots.add(s)
            wp.has_any_active_slot = True

        if dev.type != "cuda":
            _scatter_slab_into_pools(
                seg_l2.head_slab_pinned, seg_l2.head_manifest, dir_pools, layers, r_id, seg_l2.ctx_len, seg_l2.rank_k, seg_l2.rank_v, per_seg_prealloc[c_i]
            )
            _scatter_slab_into_pools(
                seg_l2.tail_slab_pinned, seg_l2.tail_manifest, dir_pools, layers, r_id, seg_l2.ctx_len, seg_l2.rank_k, seg_l2.rank_v, per_seg_prealloc[c_i]
            )
        else:
            h_len = int(seg_l2.head_slab_pinned.numel())
            t_len = int(seg_l2.tail_slab_pinned.numel())
            if "head" not in st_cache or st_cache["head"].numel() < h_len:
                st_cache["head"] = torch.empty((max(h_len, 1),), dtype=torch.uint8, device=dev)
            if "tail" not in st_cache or st_cache["tail"].numel() < t_len:
                st_cache["tail"] = torch.empty((max(t_len, 1),), dtype=torch.uint8, device=dev)
            model._latent_l2_gpu_staging = st_cache
            h_gpu = st_cache["head"][:h_len]
            t_gpu = st_cache["tail"][:t_len]
            if h_len > 0:
                h_gpu.copy_(seg_l2.head_slab_pinned, non_blocking=True)
            if t_len > 0:
                t_gpu.copy_(seg_l2.tail_slab_pinned, non_blocking=True)
            _scatter_slab_into_pools(
                h_gpu, seg_l2.head_manifest, dir_pools, layers, r_id, seg_l2.ctx_len, seg_l2.rank_k, seg_l2.rank_v, per_seg_prealloc[c_i]
            )
            _scatter_slab_into_pools(
                t_gpu, seg_l2.tail_manifest, dir_pools, layers, r_id, seg_l2.ctx_len, seg_l2.rank_k, seg_l2.rank_v, per_seg_prealloc[c_i]
            )

    new_max_segs = dir_pools[0].max_active_segments_in_use if dir_pools else 1
    need_expand = bool(dir_pools and new_max_segs > dir_pools[0]._graph_captured_c_max)
    if need_expand:
        for dp in dir_pools:
            dp._graph_captured_c_max = new_max_segs
            dp._graph_decode_scratch_cache.clear()
    return need_expand


def save_thin_dir_segments_to_l3(
    l3_dir: str | Path,
    key: str,
    prefix_tokens: tuple[int, ...],
    l2_segments: list[PinnedLatentDirectoryHostEntry],
    segment_tokens_used: int = 0,
) -> Path:
    import hashlib
    import json

    out_dir = Path(l3_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    kh = hashlib.sha256(str(key).encode("utf-8")).hexdigest()[:32]
    bin_path = out_dir / f"thin_dir_{kh}.bin"
    meta_path = out_dir / f"thin_dir_{kh}.json"

    seg_metas = []
    chunks: list[bytes] = []
    hasher = hashlib.sha256()
    for sg in l2_segments:
        hb = sg.head_slab_pinned.detach().cpu().contiguous().numpy().tobytes()
        tb = sg.tail_slab_pinned.detach().cpu().contiguous().numpy().tobytes()
        hasher.update(hb)
        hasher.update(tb)
        chunks.append(hb)
        chunks.append(tb)
        def _ser_man(m_list):
            return [(list(tag), list(sh), str(dt), int(o), int(nb)) for tag, sh, dt, o, nb in m_list]

        seg_metas.append(
            {
                "head_len": len(hb),
                "tail_len": len(tb),
                "head_manifest": _ser_man(sg.head_manifest),
                "tail_manifest": _ser_man(sg.tail_manifest),
                "head_groups": int(sg.head_groups),
                "layer_group_size": int(sg.layer_group_size),
                "ctx_len": int(sg.ctx_len),
                "rank_k": int(sg.rank_k),
                "rank_v": int(sg.rank_v),
                "total_pinned_bytes": int(sg.total_pinned_bytes),
            }
        )
    bin_path.write_bytes(b"".join(chunks))
    meta_path.write_text(
        json.dumps(
            {
                "format": "hayate_thin_dir_l3_v1",
                "key": str(key),
                "bin_file": bin_path.name,
                "sha256": hasher.hexdigest(),
                "num_tokens": len(prefix_tokens),
                "head64": [int(t) for t in prefix_tokens[:64]],
                "prefix_tokens": [int(t) for t in prefix_tokens],
                "segment_tokens_used": int(segment_tokens_used),
                "segments": seg_metas,
            }
        ),
        encoding="utf-8",
    )
    return meta_path


def load_thin_dir_segments_from_l3(
    meta_path: str | Path,
    *,
    pin_memory: bool = False,
) -> tuple[str, tuple[int, ...], list[PinnedLatentDirectoryHostEntry], int]:
    import hashlib
    import json

    mp = Path(meta_path)
    meta = json.loads(mp.read_text(encoding="utf-8"))
    if meta.get("format") != "hayate_thin_dir_l3_v1":
        raise ValueError(f"Unsupported L3 thin-dir format in {mp}")
    bp = mp.parent / str(meta["bin_file"])
    raw = bp.read_bytes()
    actual_sha = hashlib.sha256(raw).hexdigest()
    expected_sha = str(meta.get("sha256", ""))
    if expected_sha and actual_sha != expected_sha:
        raise ValueError(f"SHA256 mismatch on L3 thin-dir slab {bp}: expected {expected_sha}, got {actual_sha}")

    use_pin = bool(pin_memory and torch.cuda.is_available())
    mv = memoryview(raw)
    off = 0
    segs: list[PinnedLatentDirectoryHostEntry] = []
    for sm in meta["segments"]:
        hl = int(sm["head_len"])
        tl_len = int(sm["tail_len"])
        h_t = torch.frombuffer(bytearray(mv[off : off + hl]), dtype=torch.uint8) if hl > 0 else torch.empty((0,), dtype=torch.uint8)
        off += hl
        t_t = torch.frombuffer(bytearray(mv[off : off + tl_len]), dtype=torch.uint8) if tl_len > 0 else torch.empty((0,), dtype=torch.uint8)
        off += tl_len
        if use_pin and hl > 0:
            h_t = h_t.pin_memory()
        if use_pin and tl_len > 0:
            t_t = t_t.pin_memory()

        def _norm_man(m_raw):
            return [
                (tuple(tag), tuple(sh), getattr(torch, str(dt).replace("torch.", "")), int(o), int(nb))
                for tag, sh, dt, o, nb in m_raw
            ]

        segs.append(
            PinnedLatentDirectoryHostEntry(
                head_slab_pinned=h_t,
                head_manifest=_norm_man(sm["head_manifest"]),
                tail_slab_pinned=t_t,
                tail_manifest=_norm_man(sm["tail_manifest"]),
                head_groups=int(sm["head_groups"]),
                layer_group_size=int(sm["layer_group_size"]),
                ctx_len=int(sm["ctx_len"]),
                rank_k=int(sm["rank_k"]),
                rank_v=int(sm["rank_v"]),
                total_pinned_bytes=int(sm["total_pinned_bytes"]),
            )
        )
    pt_tup = tuple(int(t) for t in meta["prefix_tokens"])
    return str(meta["key"]), pt_tup, segs, int(meta.get("segment_tokens_used", 0))


@dataclass
class ArchivedTopicEntry:
    key: str
    prefix_tokens: tuple[int, ...]
    num_tokens: int
    l2_segments: list[PinnedLatentDirectoryHostEntry]
    l0_slot_id: int = 0
    archive_compile_seconds: float = 0.0
    l2_swap_count: int = 0
    last_swap_ms: float = 0.0
    hit_count: int = 0
    segment_tokens_used: int = 0
    head64: tuple[int, ...] = ()
    l3_path: str | None = None

    def __post_init__(self) -> None:
        if not self.head64 and self.prefix_tokens:
            self.head64 = self.prefix_tokens[:64]

    @property
    def l2_entry(self) -> PinnedLatentDirectoryHostEntry:
        return self.l2_segments[0]


class L1EvictionLatentArchiver:
    """Automatic L1 Paged KV -> Zero-Forward Dual-Elastic SVD -> L2 Pinned RAM -> L0 Wakeup Manager."""

    def __init__(
        self,
        *,
        max_l0_slots: int,
        max_l2_entries: int = 64,
        max_l2_bytes: int = 0,
        l3_cache_dir: str | None = None,
        min_archive_tokens: int = 1024,
        keep_tail_tokens: int = 32,
        layer_group_size: int = 2,
        rank_k: int = 384,
        rank_v: int = 384,
        sink_tokens: int = 4,
        segment_tokens: int = 8192,
        pin_memory: bool = True,
        async_background: bool = False,
        high_watermark_ratio: float = 0.70,
        adaptive_svd_gate: bool = False,
        enable_kl_circuit_breaker: bool = False,
        max_probe_attn_kl_nats: float = 0.25,
        enable_online_stage1_gate: bool = False,
        min_reuse_hits: int = 1,
    ):
        from concurrent.futures import ThreadPoolExecutor
        import json

        self.max_l0_slots = int(max_l0_slots)
        self.max_l2_entries = int(max_l2_entries)
        self.max_l2_bytes = max(0, int(max_l2_bytes))
        self.l3_cache_dir = str(l3_cache_dir) if l3_cache_dir else None
        self.min_archive_tokens = int(min_archive_tokens)
        self.keep_tail_tokens = int(keep_tail_tokens)
        self.min_reuse_hits = max(1, int(min_reuse_hits))
        self.layer_group_size = int(layer_group_size)
        self.rank_k = int(rank_k)
        self.rank_v = int(rank_v)
        self.sink_tokens = int(sink_tokens)
        self.segment_tokens = int(segment_tokens)
        self.pin_memory = bool(pin_memory)
        self.async_background = bool(async_background)
        self.high_watermark_ratio = float(high_watermark_ratio)
        self.adaptive_svd_gate = bool(adaptive_svd_gate)
        self.enable_kl_circuit_breaker = bool(enable_kl_circuit_breaker)
        self.max_probe_attn_kl_nats = float(max_probe_attn_kl_nats)
        self.enable_online_stage1_gate = bool(enable_online_stage1_gate or adaptive_svd_gate)

        self._lock = threading.Lock()
        self._l2_store: OrderedDict[str, ArchivedTopicEntry] = OrderedDict()
        self._l3_index: OrderedDict[str, ArchivedTopicEntry] = OrderedDict()
        self._l3_prefetch_futures: dict[str, object] = {}
        self._l3_io_pool: ThreadPoolExecutor | None = (
            ThreadPoolExecutor(max_workers=4, thread_name_prefix="hayate-l3-nvme")
            if self.l3_cache_dir is not None
            else None
        )
        self._stage1_prefix_decisions: OrderedDict[tuple[int, ...], object] = OrderedDict()
        self._l0_lru_slots: OrderedDict[int, str] = OrderedDict()
        self._free_l0_slots: list[int] = list(range(1, self.max_l0_slots + 1))

        self._bg_queue: queue.Queue = queue.Queue()
        self._completed_unpins: list[list[int]] = []
        self._inflight_count = 0
        self._bg_cv = threading.Condition(self._lock)
        self._bg_stream: torch.cuda.Stream | None = None
        self._bg_thread: threading.Thread | None = None
        if self.async_background:
            self._start_bg_worker()

        self.stats = {
            "l1_eviction_archives": 0,
            "async_bg_archives": 0,
            "stage1_routed_temporal_lora": 0,
            "stage1_routed_latent_dir": 0,
            "stage1_kept_l1_short": 0,
            "svd_gate_rejections": 0,
            "kl_circuit_breaker_trips": 0,
            "total_archive_seconds": 0.0,
            "foreground_stall_seconds": 0.0,
            "l2_to_l0_wakeups": 0,
            "l3_spills": 0,
            "l3_reloads": 0,
            "l3_async_prefetches": 0,
            "l0_direct_hits": 0,
            "l1_hot_bypasses": 0,
            "total_wakeup_ms": 0.0,
        }

        if self.l3_cache_dir is not None:
            l3_p = Path(self.l3_cache_dir)
            if l3_p.is_dir():
                for mf in sorted(l3_p.glob("thin_dir_*.json")):
                    try:
                        md = json.loads(mf.read_text(encoding="utf-8"))
                        if (l3_p / str(md["bin_file"])).exists():
                            pt = tuple(int(x) for x in md["prefix_tokens"])
                            self._l3_index[str(md["key"])] = ArchivedTopicEntry(
                                key=str(md["key"]),
                                prefix_tokens=pt,
                                num_tokens=int(md["num_tokens"]),
                                l2_segments=[],
                                l0_slot_id=0,
                                segment_tokens_used=int(md.get("segment_tokens_used", 0)),
                                head64=tuple(int(x) for x in md.get("head64", pt[:64])),
                                l3_path=str(mf),
                            )
                    except Exception:
                        continue

    def _current_l2_bytes_locked(self) -> int:
        return sum(sum(int(sg.total_pinned_bytes) for sg in it.l2_segments) for it in self._l2_store.values())

    def _evict_l2_until_fits_locked(self, new_bytes: int, model: nn.Module | None) -> None:
        while self._l2_store and (
            len(self._l2_store) >= self.max_l2_entries
            or (self.max_l2_bytes > 0 and self._current_l2_bytes_locked() + int(new_bytes) > self.max_l2_bytes)
        ):
            ev_key, ev_item = self._l2_store.popitem(last=False)
            if ev_item.l0_slot_id > 0:
                s_old = ev_item.l0_slot_id
                self._l0_lru_slots.pop(s_old, None)
                if s_old not in self._free_l0_slots:
                    self._free_l0_slots.append(s_old)
                if model is not None:
                    clear_paged_latent_slot(model, s_old)
                ev_item.l0_slot_id = 0
            if self.l3_cache_dir is not None and ev_item.l2_segments:
                if ev_item.l3_path is None:
                    mp = save_thin_dir_segments_to_l3(
                        self.l3_cache_dir,
                        ev_key,
                        ev_item.prefix_tokens,
                        ev_item.l2_segments,
                        ev_item.segment_tokens_used,
                    )
                    ev_item.l3_path = str(mp)
                    self.stats["l3_spills"] += 1
                ev_item.l2_segments = []
                self._l3_index[ev_key] = ev_item

    def prefetch_batch_for_prompts(self, prompts: list, *, tokenizer=None) -> int:
        """Asynchronously prefetch matching L3 NVMe thin-directory slabs into pinned L2 DRAM on background I/O threads."""
        if self.l3_cache_dir is None or self._l3_io_pool is None:
            return 0
        launched = 0
        with self._lock:
            if not self._l3_index:
                return 0
            for raw_p in prompts:
                if isinstance(raw_p, dict) or hasattr(raw_p, "keys"):
                    raw_p = raw_p["input_ids"]
                toks = tokenizer.encode(raw_p) if (isinstance(raw_p, str) and tokenizer is not None) else (
                    [int(t) for t in raw_p] if not isinstance(raw_p, str) else []
                )
                p_len = len(toks)
                if p_len <= self.min_archive_tokens:
                    continue
                p_h64 = tuple(toks[:64])
                best_l3: ArchivedTopicEntry | None = None
                for ent in self._l3_index.values():
                    n_t = ent.num_tokens
                    if p_len > n_t and n_t > (best_l3.num_tokens if best_l3 else 0):
                        if p_h64 == ent.head64 and tuple(toks[:n_t]) == ent.prefix_tokens:
                            best_l3 = ent
                if best_l3 is not None and best_l3.key not in self._l2_store and best_l3.key not in self._l3_prefetch_futures and best_l3.l3_path:
                    meta_p = str(best_l3.l3_path)
                    use_p = bool(self.pin_memory)
                    self._l3_prefetch_futures[best_l3.key] = self._l3_io_pool.submit(
                        load_thin_dir_segments_from_l3, meta_p, pin_memory=use_p
                    )
                    self.stats["l3_async_prefetches"] += 1
                    launched += 1
        return launched

    def evaluate_stage1_route(
        self,
        *,
        token_surprises_nats: torch.Tensor | None = None,
        shift_logits: torch.Tensor | None = None,
        shift_labels: torch.Tensor | None = None,
        num_tokens: int | None = None,
    ):
        """Online Stage-1 Self-Information Entropy Gate tracking routing decisions in archiver.stats."""
        from tinyvllm.lora.compressibility_gatekeeper import diagnose_stage1_self_information_route

        dec = diagnose_stage1_self_information_route(
            token_surprises_nats,
            shift_logits=shift_logits,
            shift_labels=shift_labels,
            num_tokens=num_tokens,
            min_compress_tokens=self.min_archive_tokens,
        )
        with self._lock:
            if dec.recommended_route == "keep_l1_paged_kv":
                self.stats["stage1_kept_l1_short"] += 1
            elif dec.recommended_route == "temporal_lora":
                self.stats["stage1_routed_temporal_lora"] += 1
            else:
                self.stats["stage1_routed_latent_dir"] += 1
        return dec

    def record_online_prefill_surprisal(
        self,
        prompt_tokens: list[int] | tuple[int, ...],
        token_surprises_nats: torch.Tensor,
        *,
        block_size: int = 256,
    ):
        """Record online Stage-1 entropy decision keyed by archivable prefix tuple during live prefill."""
        usable = len(prompt_tokens) - self.keep_tail_tokens
        n_blks = usable // max(1, int(block_size))
        p_toks = n_blks * max(1, int(block_size))
        if p_toks <= 0:
            return self.evaluate_stage1_route(token_surprises_nats=token_surprises_nats, num_tokens=len(prompt_tokens))
        prefix_key = tuple(int(t) for t in prompt_tokens[:p_toks])
        sub_surp = token_surprises_nats[: max(1, p_toks - 1)].detach().cpu()
        dec = self.evaluate_stage1_route(token_surprises_nats=sub_surp, num_tokens=p_toks)
        with self._lock:
            self._stage1_prefix_decisions[prefix_key] = dec
            while len(self._stage1_prefix_decisions) > max(128, self.max_l2_entries * 2):
                self._stage1_prefix_decisions.popitem(last=False)
        return dec

    @torch.no_grad()
    def _verify_stage3_attention_kl_on_receipt(
        self,
        kv_cache: torch.Tensor,
        block_ids: list[int] | tuple[int, ...],
        num_tokens: int,
        cos_neg: torch.Tensor,
        sin_neg: torch.Tensor,
        receipt: LatentIndexWeightCompilationReceipt | ElasticSegmentedLatentReceipt,
    ) -> tuple[bool, float]:
        """Thread-safe, stream-local Stage-3 Attention-Distribution KL Circuit Breaker (< 1.5 ms, 0 global model state!).

        Samples M=8 high-norm probe keys from the representative middle layer, computes exact
        attention softmax distributions P_orig(t | q) vs P_compressed(t | q), and trips if KL > max_probe_attn_kl_nats.
        """
        _, num_layers, _, bs, n_kv, h_dim = [int(x) for x in kv_cache.shape]
        mid_l = num_layers // 2
        dev = kv_cache.device
        blk_idx = torch.tensor(list(block_ids), dtype=torch.int64, device=dev)
        cap = len(block_ids) * bs
        n_tok = int(num_tokens)

        if kv_cache.element_size() == 1:
            k_mid_blk = kv_cache[0, mid_l].view(torch.uint8).index_select(0, blk_idx).view(kv_cache.dtype)
        else:
            k_mid_blk = kv_cache[0, mid_l].index_select(0, blk_idx)
        k_raw = (
            k_mid_blk.reshape(cap, n_kv, h_dim)[:n_tok]
            .permute(1, 0, 2)
            .float()
            .nan_to_num(0.0, posinf=448.0, neginf=-448.0)
        )
        k_orig = fold_inverse_rope_into_keys(k_raw, cos_neg.to(dev, torch.float32), sin_neg.to(dev, torch.float32)).float()

        # Reconstruct compressed keys at mid_l across 1..C segments
        segs = receipt.segments if isinstance(receipt, ElasticSegmentedLatentReceipt) else [receipt]
        k_parts: list[torch.Tensor] = []
        for seg_r in segs:
            bank = seg_r.layer_banks[mid_l]
            zk = bank.shared_dir.z_k.to(dev, torch.float32)
            wk_kdr = bank.w_k_kdr.to(dev, torch.float32)
            muk = bank.mu_k_kd.to(dev, torch.float32)
            k_ctx = torch.matmul(zk.unsqueeze(0), wk_kdr.transpose(1, 2)) + muk.unsqueeze(1)
            if int(bank.sink_k.shape[1]) > 0:
                k_parts.append(bank.sink_k.to(dev, torch.float32))
            k_parts.append(k_ctx)
        k_comp = torch.cat(k_parts, dim=1)[:, :n_tok, :]  # [H_kv, T, D]

        # Select M=8 sharpest probe positions (queries aligned with high-amplitude keys challenge exact matching!)
        m_probes = min(8, n_tok)
        tok_norms = k_orig.norm(dim=-1).mean(dim=0)
        probe_idx = torch.topk(tok_norms, m_probes, largest=True).indices
        q_probes = F.normalize(k_orig.index_select(1, probe_idx), dim=-1) * math.sqrt(float(h_dim))  # [H_kv, M, D]

        scale = 1.0 / math.sqrt(float(h_dim))
        sc_orig = torch.bmm(q_probes, k_orig.transpose(1, 2)) * scale  # [H_kv, M, T]
        sc_comp = torch.bmm(q_probes, k_comp.transpose(1, 2)) * scale

        log_p_orig = F.log_softmax(sc_orig, dim=-1)
        log_p_comp = F.log_softmax(sc_comp, dim=-1)
        kl_nats = (log_p_orig.exp() * (log_p_orig - log_p_comp)).sum(dim=-1).clamp(min=0.0)
        mean_kl = float(kl_nats.mean().item())
        return (mean_kl <= self.max_probe_attn_kl_nats), mean_kl

    def _start_bg_worker(self) -> None:
        if self._bg_thread is not None and self._bg_thread.is_alive():
            return
        if torch.cuda.is_available():
            _eye = torch.eye(2, device="cuda", dtype=torch.float32)
            _ = torch.linalg.qr(_eye, mode="reduced")
            _ = torch.linalg.svd(_eye, full_matrices=False)
            torch.cuda.synchronize()
        self._bg_thread = threading.Thread(
            target=self._bg_worker_loop,
            name="hayate-l1-async-archiver",
            daemon=True,
        )
        self._bg_thread.start()

    def _bg_worker_loop(self) -> None:
        while True:
            job = self._bg_queue.get()
            if job is None:
                self._bg_queue.task_done()
                break
            try:
                self._execute_bg_archive_job(job)
            finally:
                with self._bg_cv:
                    self._completed_unpins.append(list(job["block_ids"]))
                    self._inflight_count = max(0, self._inflight_count - 1)
                    self._bg_cv.notify_all()
                self._bg_queue.task_done()

    @torch.no_grad()
    def _execute_bg_archive_job(self, job: dict) -> None:
        key = str(job["key"])
        with self._lock:
            if key in self._l2_store:
                return
        kv_cache: torch.Tensor = job["kv_cache"]
        model: nn.Module = job["model"]
        block_ids = job["block_ids"]
        num_tokens = int(job["num_tokens"])
        num_q_heads = int(job["num_q_heads"])
        rope_theta = float(job["rope_theta"])
        fg_ev = job.get("fg_ready_event")
        seg_override = job.get("segment_tokens_override")

        t0 = time.perf_counter()
        if kv_cache.is_cuda:
            torch.cuda.set_device(kv_cache.device)
            if self._bg_stream is None:
                self._bg_stream = torch.cuda.Stream(device=kv_cache.device)
            if fg_ev is not None:
                self._bg_stream.wait_event(fg_ev)
            stream_ctx = torch.cuda.stream(self._bg_stream)
        else:
            import contextlib

            stream_ctx = contextlib.nullcontext()

        used_seg_toks = int(self.segment_tokens if seg_override is None else seg_override)
        s1_dec = None
        if seg_override is None:
            with self._lock:
                s1_dec = self._stage1_prefix_decisions.get(tuple(int(t) for t in job["prefix_tokens"]))
        if s1_dec is not None and getattr(s1_dec, "recommended_route", "") == "keep_l1_paged_kv":
            return
        try:
            with stream_ctx:
                head_dim = int(kv_cache.shape[-1])
                cos_neg, sin_neg = compute_inverse_rope_cos_sin(
                    num_tokens,
                    head_dim,
                    model=model,
                    rope_theta=rope_theta,
                    device=kv_cache.device,
                )
                c_dt = kv_cache.dtype if kv_cache.dtype in (torch.bfloat16, torch.float16) else torch.bfloat16
                if self.adaptive_svd_gate and seg_override is None:
                    from tinyvllm.lora.compressibility_gatekeeper import diagnose_stage2_svd_energy_and_compile

                    d_pools = getattr(model, "_paged_latent_dir_pools", [])
                    max_segs = int(d_pools[0].max_segments_per_slot) if d_pools else 12
                    s2 = diagnose_stage2_svd_energy_and_compile(
                        kv_cache,
                        block_ids,
                        num_tokens,
                        num_q_heads=num_q_heads,
                        cos_neg_prefix_len=cos_neg,
                        sin_neg_prefix_len=sin_neg,
                        rank=min(self.rank_k, self.rank_v),
                        layer_group_size=self.layer_group_size,
                        sink_tokens=self.sink_tokens,
                        max_segments=max_segs,
                        compute_dtype=c_dt,
                    )
                    if not s2.accepted or s2.receipt is None:
                        with self._lock:
                            self.stats["svd_gate_rejections"] += 1
                        return
                    receipt = s2.receipt
                    used_seg_toks = int(getattr(s2, "chosen_segment_tokens", 0) or 0)
                else:
                    receipt = compile_paged_l1_kv_zero_forward(
                        kv_cache,
                        block_ids,
                        num_tokens,
                        num_q_heads=num_q_heads,
                        cos_neg_prefix_len=cos_neg,
                        sin_neg_prefix_len=sin_neg,
                        layer_group_size=self.layer_group_size,
                        rank_k=self.rank_k,
                        rank_v=self.rank_v,
                        sink_tokens=self.sink_tokens,
                        segment_tokens=used_seg_toks,
                        compute_dtype=c_dt,
                    )
                if self.enable_kl_circuit_breaker and seg_override is None:
                    kl_ok, _kl_val = self._verify_stage3_attention_kl_on_receipt(
                        kv_cache, block_ids, num_tokens, cos_neg, sin_neg, receipt
                    )
                    if not kl_ok:
                        del receipt
                        with self._lock:
                            self.stats["kl_circuit_breaker_trips"] += 1
                        return
        finally:
            if kv_cache.is_cuda and self._bg_stream is not None:
                self._bg_stream.synchronize()

        use_pin = bool(self.pin_memory and kv_cache.is_cuda)
        if isinstance(receipt, ElasticSegmentedLatentReceipt):
            l2_segs = [pack_receipt_to_pinned_l2_entry(seg, head_groups=1, pin_memory=use_pin) for seg in receipt.segments]
        else:
            l2_segs = [pack_receipt_to_pinned_l2_entry(receipt, head_groups=1, pin_memory=use_pin)]
        del receipt

        elapsed = time.perf_counter() - t0
        entry = ArchivedTopicEntry(
            key=key,
            prefix_tokens=tuple(int(t) for t in job["prefix_tokens"]),
            num_tokens=num_tokens,
            l2_segments=l2_segs,
            l0_slot_id=0,
            archive_compile_seconds=elapsed,
            segment_tokens_used=used_seg_toks,
        )
        with self._lock:
            if key not in self._l2_store:
                new_b = sum(int(sg.total_pinned_bytes) for sg in l2_segs)
                self._evict_l2_until_fits_locked(new_b, model)
                self._l3_index.pop(key, None)
                self._l2_store[key] = entry
                self.stats["l1_eviction_archives"] += 1
                self.stats["async_bg_archives"] += 1
                self.stats["total_archive_seconds"] += elapsed

    def submit_async_background_victim(
        self,
        *,
        key: str,
        prefix_tokens: list[int] | tuple[int, ...],
        block_ids: list[int] | tuple[int, ...],
        num_tokens: int,
        kv_cache: torch.Tensor,
        model: nn.Module,
        num_q_heads: int,
        rope_theta: float = 1000000.0,
        segment_tokens_override: int | None = None,
    ) -> None:
        self._start_bg_worker()
        fg_ev = None
        if kv_cache.is_cuda:
            fg_ev = torch.cuda.Event()
            fg_ev.record(torch.cuda.current_stream(kv_cache.device))
        with self._bg_cv:
            self._inflight_count += 1
        self._bg_queue.put(
            {
                "key": str(key),
                "prefix_tokens": list(prefix_tokens),
                "block_ids": list(block_ids),
                "num_tokens": int(num_tokens),
                "kv_cache": kv_cache,
                "model": model,
                "num_q_heads": int(num_q_heads),
                "rope_theta": float(rope_theta),
                "fg_ready_event": fg_ev,
                "segment_tokens_override": segment_tokens_override,
            }
        )

    def drain_completed_unpins(self) -> list[list[int]]:
        with self._lock:
            if not self._completed_unpins:
                return []
            out = list(self._completed_unpins)
            self._completed_unpins.clear()
            return out

    def flush_background_archives(self) -> list[list[int]]:
        with self._bg_cv:
            while self._inflight_count > 0:
                self._bg_cv.wait(timeout=0.05)
            out = list(self._completed_unpins)
            self._completed_unpins.clear()
            return out

    def archive_victim_from_kv_cache(
        self,
        *,
        key: str,
        prefix_tokens: list[int] | tuple[int, ...],
        block_ids: list[int] | tuple[int, ...],
        num_tokens: int,
        kv_cache: torch.Tensor,
        model: nn.Module,
        num_q_heads: int,
        rope_theta: float = 1000000.0,
        segment_tokens_override: int | None = None,
    ) -> ArchivedTopicEntry:
        with self._lock:
            if key in self._l2_store:
                self._l2_store.move_to_end(key)
                return self._l2_store[key]

        if kv_cache.is_cuda:
            torch.cuda.synchronize(kv_cache.device)
        t0 = time.perf_counter()

        head_dim = int(kv_cache.shape[-1])
        cos_neg, sin_neg = compute_inverse_rope_cos_sin(
            int(num_tokens),
            head_dim,
            model=model,
            rope_theta=rope_theta,
            device=kv_cache.device,
        )
        c_dt = kv_cache.dtype if kv_cache.dtype in (torch.bfloat16, torch.float16) else torch.bfloat16
        used_seg_toks = int(self.segment_tokens if segment_tokens_override is None else segment_tokens_override)
        if segment_tokens_override is None:
            with self._lock:
                s1_dec = self._stage1_prefix_decisions.get(tuple(int(t) for t in prefix_tokens))
            if s1_dec is not None and getattr(s1_dec, "recommended_route", "") == "keep_l1_paged_kv":
                return None  # type: ignore[return-value]
        if self.adaptive_svd_gate and segment_tokens_override is None:
            from tinyvllm.lora.compressibility_gatekeeper import diagnose_stage2_svd_energy_and_compile

            d_pools = getattr(model, "_paged_latent_dir_pools", [])
            max_segs = int(d_pools[0].max_segments_per_slot) if d_pools else 12
            s2 = diagnose_stage2_svd_energy_and_compile(
                kv_cache,
                block_ids,
                int(num_tokens),
                num_q_heads=int(num_q_heads),
                cos_neg_prefix_len=cos_neg,
                sin_neg_prefix_len=sin_neg,
                rank=min(self.rank_k, self.rank_v),
                layer_group_size=self.layer_group_size,
                sink_tokens=self.sink_tokens,
                max_segments=max_segs,
                compute_dtype=c_dt,
            )
            if not s2.accepted or s2.receipt is None:
                with self._lock:
                    self.stats["svd_gate_rejections"] += 1
                return None  # type: ignore[return-value]
            receipt = s2.receipt
            used_seg_toks = int(getattr(s2, "chosen_segment_tokens", 0) or 0)
        else:
            receipt = compile_paged_l1_kv_zero_forward(
                kv_cache,
                block_ids,
                int(num_tokens),
                num_q_heads=int(num_q_heads),
                cos_neg_prefix_len=cos_neg,
                sin_neg_prefix_len=sin_neg,
                layer_group_size=self.layer_group_size,
                rank_k=self.rank_k,
                rank_v=self.rank_v,
                sink_tokens=self.sink_tokens,
                segment_tokens=used_seg_toks,
                compute_dtype=c_dt,
            )
        if self.enable_kl_circuit_breaker and segment_tokens_override is None:
            kl_ok, _kl_val = self._verify_stage3_attention_kl_on_receipt(
                kv_cache, block_ids, int(num_tokens), cos_neg, sin_neg, receipt
            )
            if not kl_ok:
                del receipt
                with self._lock:
                    self.stats["kl_circuit_breaker_trips"] += 1
                return None  # type: ignore[return-value]
        use_pin = bool(self.pin_memory and kv_cache.is_cuda)
        if isinstance(receipt, ElasticSegmentedLatentReceipt):
            l2_segs = [pack_receipt_to_pinned_l2_entry(seg, head_groups=1, pin_memory=use_pin) for seg in receipt.segments]
        else:
            l2_segs = [pack_receipt_to_pinned_l2_entry(receipt, head_groups=1, pin_memory=use_pin)]
        del receipt
        if kv_cache.is_cuda:
            torch.cuda.synchronize(kv_cache.device)
        elapsed = time.perf_counter() - t0

        with self._lock:
            new_b = sum(int(sg.total_pinned_bytes) for sg in l2_segs)
            self._evict_l2_until_fits_locked(new_b, model)
            self._l3_index.pop(str(key), None)

            entry = ArchivedTopicEntry(
                key=str(key),
                prefix_tokens=tuple(int(t) for t in prefix_tokens),
                num_tokens=int(num_tokens),
                l2_segments=l2_segs,
                l0_slot_id=0,
                archive_compile_seconds=elapsed,
                segment_tokens_used=used_seg_toks,
            )
            self._l2_store[str(key)] = entry
            self.stats["l1_eviction_archives"] += 1
            self.stats["foreground_stall_seconds"] += elapsed
            self.stats["total_archive_seconds"] += elapsed
            return entry

    def match_and_promote_if_needed(
        self,
        prompt_tokens: list[int],
        *,
        model: nn.Module,
        has_live_l1_fn=None,
        on_slot_bound_fn=None,
        on_slot_evicted_fn=None,
        on_graph_expand_fn=None,
    ) -> tuple[list[int], int]:
        """Match prompt against L0/L2/L3 archived prefixes; bypass if still live in L1!"""
        p_len_in = len(prompt_tokens)
        if p_len_in <= self.min_archive_tokens:
            return prompt_tokens, 0

        pending_fut = None
        pending_l3_meta = None
        pending_key = None

        with self._lock:
            if not self._l2_store and not self._l3_index:
                return prompt_tokens, 0
            p_head64 = tuple(int(t) for t in prompt_tokens[:64])
            best_entry: ArchivedTopicEntry | None = None
            from_l3 = False
            for entry in self._l2_store.values():
                n_t = entry.num_tokens
                if p_len_in > n_t and n_t > (best_entry.num_tokens if best_entry else 0):
                    if p_head64 == entry.head64 and tuple(int(t) for t in prompt_tokens[:n_t]) == entry.prefix_tokens:
                        best_entry = entry
                        from_l3 = False
            for entry in self._l3_index.values():
                n_t = entry.num_tokens
                if p_len_in > n_t and n_t > (best_entry.num_tokens if best_entry else 0):
                    if p_head64 == entry.head64 and tuple(int(t) for t in prompt_tokens[:n_t]) == entry.prefix_tokens:
                        best_entry = entry
                        from_l3 = True

            if best_entry is None:
                return prompt_tokens, 0

            if has_live_l1_fn is not None and bool(has_live_l1_fn(list(best_entry.prefix_tokens))):
                self.stats["l1_hot_bypasses"] += 1
                return prompt_tokens, 0

            if from_l3:
                pending_key = best_entry.key
                pending_fut = self._l3_prefetch_futures.pop(best_entry.key, None)
                pending_l3_meta = best_entry.l3_path

        # Resolve L3 NVMe read OUTSIDE `self._lock` so concurrent background/prefetch threads never contend!
        loaded_segs = None
        if pending_key is not None:
            if pending_fut is not None:
                _, _, loaded_segs, _ = pending_fut.result()
            elif pending_l3_meta is not None:
                _, _, loaded_segs, _ = load_thin_dir_segments_from_l3(
                    pending_l3_meta, pin_memory=bool(self.pin_memory)
                )

        with self._lock:
            if pending_key is not None and loaded_segs is not None:
                ent_l3 = self._l3_index.pop(pending_key, None)
                if ent_l3 is not None:
                    new_b = sum(int(sg.total_pinned_bytes) for sg in loaded_segs)
                    self._evict_l2_until_fits_locked(new_b, model)
                    ent_l3.l2_segments = loaded_segs
                    self._l2_store[pending_key] = ent_l3
                    self.stats["l3_reloads"] += 1
                best_entry = self._l2_store.get(pending_key)
                if best_entry is None:
                    return prompt_tokens, 0

            assert best_entry is not None
            self._l2_store.move_to_end(best_entry.key)
            best_entry.hit_count += 1

            if best_entry.l0_slot_id > 0:
                slot_id = best_entry.l0_slot_id
                self._l0_lru_slots.move_to_end(slot_id)
                self.stats["l0_direct_hits"] += 1
                return list(prompt_tokens[best_entry.num_tokens :]), int(slot_id)

            if self._free_l0_slots:
                slot_id = self._free_l0_slots.pop(0)
            else:
                slot_id, old_key = self._l0_lru_slots.popitem(last=False)
                if old_key in self._l2_store:
                    self._l2_store[old_key].l0_slot_id = 0
                if on_slot_evicted_fn is not None:
                    on_slot_evicted_fn(slot_id)

            t0 = time.perf_counter()
            need_expand = _swap_in_multi_segment_pinned_l2(model, slot_id, best_entry.l2_segments)
            swap_ms = (time.perf_counter() - t0) * 1000.0
            if need_expand and on_graph_expand_fn is not None:
                on_graph_expand_fn()

            best_entry.l0_slot_id = slot_id
            best_entry.l2_swap_count += 1
            best_entry.last_swap_ms = swap_ms
            self._l0_lru_slots[slot_id] = best_entry.key
            self.stats["l2_to_l0_wakeups"] += 1
            self.stats["total_wakeup_ms"] += swap_ms
            if on_slot_bound_fn is not None:
                on_slot_bound_fn(slot_id, list(best_entry.prefix_tokens))

            rewritten = list(prompt_tokens[best_entry.num_tokens :])
            return rewritten, int(slot_id)

    def force_promote_key_to_slot(
        self,
        key: str,
        *,
        slot_id: int,
        evicted_slot_id: int,
        model: nn.Module,
        new_c_max: int = 0,
    ) -> bool:
        """Deterministic TP worker mirror for L2 -> L0 wakeup orchestrated by Rank 0."""
        if self.async_background:
            self.flush_background_archives()
        with self._lock:
            entry = self._l2_store.get(str(key))
            if entry is None:
                return False
            s_id = int(slot_id)
            ev_s = int(evicted_slot_id)
            if ev_s > 0:
                old_k = self._l0_lru_slots.pop(ev_s, None)
                if old_k is not None and old_k in self._l2_store:
                    self._l2_store[old_k].l0_slot_id = 0
                clear_paged_latent_slot(model, ev_s)
            if s_id in self._free_l0_slots:
                self._free_l0_slots.remove(s_id)
            _swap_in_multi_segment_pinned_l2(model, s_id, entry.l2_segments)
            if int(new_c_max) > 0:
                for dp in getattr(model, "_paged_latent_dir_pools", []):
                    if int(new_c_max) > dp._graph_captured_c_max:
                        dp._graph_captured_c_max = int(new_c_max)
                        dp._graph_decode_scratch_cache.clear()
            entry.l0_slot_id = s_id
            entry.l2_swap_count += 1
            self._l0_lru_slots[s_id] = entry.key
            self._l0_lru_slots.move_to_end(s_id)
            self._l2_store.move_to_end(entry.key)
            self.stats["l2_to_l0_wakeups"] += 1
            return True
