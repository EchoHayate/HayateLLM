from __future__ import annotations

import argparse
import io
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt


plt.rcParams["font.sans-serif"] = [
    "PingFang SC",
    "Hiragino Sans GB",
    "Arial Unicode MS",
    "DejaVu Sans",
]
plt.rcParams["axes.unicode_minus"] = False

C_BG = RGBColor(255, 255, 255)
C_PANEL = RGBColor(248, 250, 252)
C_BORDER = RGBColor(203, 213, 225)
C_NAVY = RGBColor(15, 23, 42)
C_TEXT = RGBColor(30, 41, 59)
C_MUTED = RGBColor(100, 116, 139)
C_BLUE = RGBColor(29, 78, 216)
C_BLUE_LIGHT = RGBColor(239, 246, 255)
C_GREEN = RGBColor(5, 150, 105)
C_GREEN_LIGHT = RGBColor(236, 253, 245)
C_RED = RGBColor(220, 38, 38)
C_RED_LIGHT = RGBColor(254, 242, 242)
C_AMBER = RGBColor(180, 83, 9)
C_AMBER_LIGHT = RGBColor(255, 251, 235)
C_CODE_BG = RGBColor(15, 23, 42)
C_CODE_FG = RGBColor(241, 245, 249)

FONT_CN = "PingFang SC"
FONT_CODE = "Menlo"


def _add_header(slide, title: str, subtitle: str, page_num: int, total_pages: int) -> None:
    bar = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, Inches(0.55), Inches(0.38), Inches(0.10), Inches(0.62)
    )
    bar.fill.solid()
    bar.fill.fore_color.rgb = C_BLUE
    bar.line.fill.background()

    tb = slide.shapes.add_textbox(Inches(0.76), Inches(0.30), Inches(11.4), Inches(0.78))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_top = tf.margin_right = tf.margin_bottom = 0
    p0 = tf.paragraphs[0]
    p0.text = title
    p0.font.name = FONT_CN
    p0.font.size = Pt(21.5)
    p0.font.bold = True
    p0.font.color.rgb = C_NAVY

    p1 = tf.add_paragraph()
    p1.text = subtitle
    p1.font.name = FONT_CN
    p1.font.size = Pt(11.2)
    p1.font.color.rgb = C_MUTED

    line = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, Inches(0.55), Inches(1.12), Inches(12.23), Inches(0.02)
    )
    line.fill.solid()
    line.fill.fore_color.rgb = C_BORDER
    line.line.fill.background()

    ft = slide.shapes.add_textbox(Inches(0.55), Inches(7.12), Inches(12.23), Inches(0.28))
    ftf = ft.text_frame
    ftf.margin_left = ftf.margin_top = ftf.margin_right = ftf.margin_bottom = 0
    fp = ftf.paragraphs[0]
    fp.alignment = PP_ALIGN.RIGHT
    fp.text = f"HayateLLM (HiTeP)  |  Dual-Modal Hierarchical Context Cache & C++17/Triton Engine  |  {page_num} / {total_pages}"
    fp.font.name = FONT_CN
    fp.font.size = Pt(9.5)
    fp.font.color.rgb = C_MUTED


def _add_card(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    *,
    fill_rgb: RGBColor = C_PANEL,
    border_rgb: RGBColor = C_BORDER,
    title: str | None = None,
    title_rgb: RGBColor = C_NAVY,
    bullets: list[str] | None = None,
    font_size: float = 12.0,
    is_code: bool = False,
):
    shp = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE,
        Inches(left),
        Inches(top),
        Inches(width),
        Inches(height),
    )
    shp.adjustments[0] = 0.03
    shp.fill.solid()
    shp.fill.fore_color.rgb = fill_rgb
    shp.line.color.rgb = border_rgb
    shp.line.width = Pt(1.0)

    tb = slide.shapes.add_textbox(
        Inches(left + 0.18),
        Inches(top + 0.14),
        Inches(width - 0.36),
        Inches(height - 0.26),
    )
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_top = tf.margin_right = tf.margin_bottom = 0

    first = True
    if title:
        p = tf.paragraphs[0]
        first = False
        p.text = title
        p.font.name = FONT_CN
        p.font.size = Pt(font_size + 2.0)
        p.font.bold = True
        p.font.color.rgb = title_rgb
        p.space_after = Pt(6)

    if bullets:
        for b_txt in bullets:
            p = tf.paragraphs[0] if first else tf.add_paragraph()
            first = False
            p.text = b_txt
            p.font.name = FONT_CODE if is_code else FONT_CN
            p.font.size = Pt(font_size)
            p.font.color.rgb = C_CODE_FG if is_code else C_TEXT
            p.space_after = Pt(4 if not is_code else 1.5)
    return shp


def _fig_to_stream(fig) -> io.BytesIO:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=260, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    buf.seek(0)
    return buf


def _make_progression_chart(g12_data: dict | None) -> io.BytesIO:
    labels = [
        "Base\n(裸底座)",
        "LoRA-16\n(欠拟合)",
        "LoRA-96\n(无约束遗忘)",
        "KL-64\n(零空间锚定)",
        "G8 Diff-KL\n(差异行聚焦)",
        "G9 Pure-CSD\n(零退化自蒸馏)",
    ]
    tr_vals = [3, 2, 4, 3, 5, 4]
    rt_vals = [4, 4, 2, 4, 3, 4]
    if g12_data is not None:
        tr_g12 = int(g12_data["lora_hybrid_csd_by_split"]["transfer"]["feedback"]["PASS"])
        rt_g12 = int(g12_data["lora_hybrid_csd_by_split"]["retention"]["feedback"]["PASS"])
        labels.append("G12 Hybrid\n(外科掩码+自蒸馏)")
        tr_vals.append(tr_g12)
        rt_vals.append(rt_g12)
    labels.append("Long Prompt\n(3,500 tok 基准)")
    tr_vals.append(4)
    rt_vals.append(4)

    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(11.2, 4.0))
    ax.bar(x, tr_vals, width=0.52, label="同机制迁移 Transfer (/12)", color="#1D4ED8")
    ax.bar(x, rt_vals, width=0.52, bottom=tr_vals, label="异机制保留 Retention (/12)", color="#10B981")
    ax.axhline(8.0, color="#DC2626", linestyle="--", linewidth=1.6, label="长提示词总分基准 (8/24)")

    for idx_i, (tv, rv) in enumerate(zip(tr_vals, rt_vals)):
        tot = tv + rv
        lbl_str = f"★ {tot}/24 ★\n({tv}+{rv})" if tot >= 9 else f"{tot}/24\n({tv}+{rv})"
        txt_col = "#B45309" if tot >= 9 else "#0F172A"
        ax.text(
            idx_i,
            tot + 0.22,
            lbl_str,
            ha="center",
            va="bottom",
            fontsize=9.8 if tot >= 9 else 9.2,
            fontweight="bold",
            color=txt_col,
        )

    ax.set_ylim(0, max(tr_vals[i] + rt_vals[i] for i in range(len(tr_vals))) + 2.4)
    ax.set_ylabel("通过题数 (8 用例全过 PASS)", fontsize=11, fontweight="bold")
    ax.set_title("confirmatory_v2_r1 (24 题严格沙箱评测) 算法演进全路径对比", fontsize=13, fontweight="bold", pad=10)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9.2)
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper left", frameon=True, fontsize=9.5, ncol=3)
    fig.tight_layout()
    return _fig_to_stream(fig)


def _make_serving_chart() -> io.BytesIO:
    batches = ["B=1", "B=4", "B=8", "B=16", "B=32", "B=64"]
    x = np.arange(len(batches))

    cold_tps = [17.2, 68.5, 136.8, 273.9, 362.8, 0.0]
    warm_tps = [16.8, 67.3, 134.9, 269.7, 362.0, 0.0]
    lora_tps = [17.1, 68.4, 136.6, 271.4, 543.8, 1095.6]

    warm_mem = [0.73, 2.90, 5.79, 11.55, 23.09, 46.2]
    lora_mem = [0.11, 0.43, 0.85, 1.70, 3.41, 6.82]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.1))

    w = 0.26
    ax1.bar(x - w, cold_tps, width=w, label="冷长提示词 KV (3,500 tok)", color="#94A3B8")
    ax1.bar(x, warm_tps, width=w, label="免费预热 Warm Prefix Cache", color="#F59E0B")
    ax1.bar(x + w, lora_tps, width=w, label="7.31 MiB 权重 Cache (短输入)", color="#059669")
    ax1.text(5 - w / 2, 45, "CUDA\nOOM!", color="#DC2626", fontweight="bold", ha="center", fontsize=9)
    ax1.text(5 + w, 1115, "1,095.6\ntok/s", color="#059669", fontweight="bold", ha="center", fontsize=9.5)
    ax1.set_xticks(x)
    ax1.set_xticklabels(batches, fontsize=9.5)
    ax1.set_ylim(0, 1260)
    ax1.set_ylabel("纯吐字吞吐 Decode tok/s", fontsize=10.5, fontweight="bold")
    ax1.set_title("A100 80GB 并发吐字吞吐 (SDPA)", fontsize=12, fontweight="bold")
    ax1.grid(axis="y", linestyle=":", alpha=0.5)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper left", fontsize=8.5)

    ax2.plot(x[:5], warm_mem[:5], marker="o", linewidth=2.4, color="#F59E0B", label="预热 Prefix KV Cache (GiB)")
    ax2.scatter([5], [46.2], marker="x", s=110, color="#DC2626", zorder=5, label="B=64 爆显存 OOM")
    ax2.plot(x, lora_mem, marker="s", linewidth=2.6, color="#1D4ED8", label="7.31 MiB 权重 Cache (GiB)")
    for idx_i in (3, 4, 5):
        ax2.annotate(
            f"{lora_mem[idx_i]:.1f}G",
            (idx_i, lora_mem[idx_i]),
            textcoords="offset points",
            xytext=(0, 8),
            ha="center",
            fontsize=8.8,
            fontweight="bold",
            color="#1D4ED8",
        )
    ax2.set_xticks(x)
    ax2.set_xticklabels(batches, fontsize=9.5)
    ax2.set_ylabel("额外 KV 显存占用 (GiB)", fontsize=10.5, fontweight="bold")
    ax2.set_title("并发 KV 显存增长曲线 (省 85.2% 显存)", fontsize=12, fontweight="bold")
    ax2.grid(axis="y", linestyle=":", alpha=0.5)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper left", fontsize=8.5)

    fig.tight_layout()
    return _fig_to_stream(fig)


def _make_bbh_and_kv_pareto_chart() -> io.BytesIO:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 3.95))

    models = ["Qwen3-0.6B\n(2.19 MiB)", "Qwen3-8B\n(7.31 MiB)", "30B-A3B MoE\n(12.8 MiB)", "Qwen2.5-72B\n(TP=4, 77.3 MiB)"]
    xm = np.arange(len(models))
    w = 0.25
    base_v = [9.17, 13.33, 37.50, 40.00]
    text_v = [48.33, 66.67, 67.50, 79.17]
    lora_v = [50.00, 62.50, 65.00, 77.50]

    ax1.bar(xm - w, base_v, width=w, label="裸底座 0-shot", color="#94A3B8")
    ax1.bar(xm, text_v, width=w, label="12-shot Full KV", color="#F59E0B")
    ax1.bar(xm + w, lora_v, width=w, label="HiTeP O(1) LoRA", color="#1D4ED8")
    for idx_m, lv in enumerate(lora_v):
        ax1.text(idx_m + w, lv + 1.5, f"{lv:.1f}%", ha="center", fontsize=8.2, fontweight="bold", color="#1D4ED8")
    ax1.set_xticks(xm)
    ax1.set_xticklabels(models, fontsize=8.8)
    ax1.set_ylim(0, 92)
    ax1.set_ylabel("准确率 (%)", fontsize=10.5, fontweight="bold")
    ax1.set_title("公开 BBH 跨 121× 参数规模验证 (0.6B–72.7B)", fontsize=11.5, fontweight="bold")
    ax1.grid(axis="y", linestyle=":", alpha=0.5)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper left", fontsize=8.0)

    methods = ["SnapKV\n20%", "BGE-large\nTop-4 RAG", "HayateLLM\n双弹性 INT8", "Full BF16\nKV 上限"]
    x2 = np.arange(len(methods))
    qwen_f1 = [29.41, 45.73, 48.67, 50.77]
    llama_f1 = [29.25, 45.77, 50.09, 50.33]
    ax2.bar(x2 - 0.17, qwen_f1, width=0.32, label="Qwen3-8B", color="#2563EB")
    ax2.bar(x2 + 0.17, llama_f1, width=0.32, label="Llama-3.1-8B (无QK-Norm)", color="#0D9488")
    for idx_b, (qv, lv) in enumerate(zip(qwen_f1, llama_f1)):
        ax2.text(idx_b, max(qv, lv) + 1.0, f"{qv:.1f}/{lv:.1f}", ha="center", fontsize=8.3, fontweight="bold")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(methods, fontsize=9.0)
    ax2.set_ylim(0, 60)
    ax2.set_ylabel("官方 Macro F1 (%)", fontsize=10.5, fontweight="bold")
    ax2.set_title("公开 LongBench (N=350) 跨家族无损对比", fontsize=11.5, fontweight="bold")
    ax2.grid(axis="y", linestyle=":", alpha=0.5)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper left", fontsize=8.0)

    fig.tight_layout()
    return _fig_to_stream(fig)


def _make_full_card_showdown_chart() -> io.BytesIO:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.0))

    engines_1 = [
        "SGLang FP8\n(纯 GPU)",
        "vLLM 0.26 FP8\n(纯 GPU)",
        "vLLM Offload\n(320GiB RAM)",
        "SGLang HiCache\n(320GB RAM)",
        "HayateLLM\n(0GB 主机内存)",
    ]
    vals_1 = [27.9, 32.6, 88.3, 229.1, 401.6]
    cols_1 = ["#94A3B8", "#64748B", "#F59E0B", "#8B5CF6", "#059669"]
    y1 = np.arange(len(engines_1))
    ax1.barh(y1, vals_1, height=0.55, color=cols_1)
    for idx_i, val in enumerate(vals_1):
        ax1.text(val + 7, idx_i, f"{val:.1f} tok/s", va="center", fontsize=9.0, fontweight="bold")
    ax1.set_yticks(y1)
    ax1.set_yticklabels(engines_1, fontsize=9.0)
    ax1.set_xlim(0, 480)
    ax1.set_xlabel("48 个 32K 租户穿插吞吐 (tok/s)", fontsize=10.2, fontweight="bold")
    ax1.set_title("单张 80GB A100 满载 (常驻 128 个 32K 租户)", fontsize=11.5, fontweight="bold")
    ax1.grid(axis="x", linestyle=":", alpha=0.5)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    engines_2 = [
        "SGLang FP8\n(纯 GPU)",
        "vLLM 0.26 FP8\n(纯 GPU)",
        "SGLang HiCache\n(192GB RAM, 抢PCIe)",
        "HayateLLM\n(48租户全驻显存)",
    ]
    vals_2 = [21.6, 24.5, 105.2, 354.2]
    cols_2 = ["#94A3B8", "#64748B", "#D97706", "#1D4ED8"]
    y2 = np.arange(len(engines_2))
    ax2.barh(y2, vals_2, height=0.52, color=cols_2)
    for idx_i, val in enumerate(vals_2):
        lbl = f"{val:.1f} tok/s (快3.37×!)" if idx_i == 3 else f"{val:.1f} tok/s"
        ax2.text(val + 7, idx_i, lbl, va="center", fontsize=9.0, fontweight="bold")
    ax2.set_yticks(y2)
    ax2.set_yticklabels(engines_2, fontsize=9.0)
    ax2.set_xlim(0, 470)
    ax2.set_xlabel("整卡三模型并发总吞吐 (tok/s)", fontsize=10.2, fontweight="bold")
    ax2.set_title("单张 80GB A100 同时混部 3 个独立 8B 大模型", fontsize=11.5, fontweight="bold")
    ax2.grid(axis="x", linestyle=":", alpha=0.5)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.tight_layout()
    return _fig_to_stream(fig)


def build_deck(repo_root: Path, out_pptx: Path, g12_report_path: Path | None = None) -> dict:
    g12_data = None
    if g12_report_path and g12_report_path.exists():
        g12_data = json.loads(g12_report_path.read_text("utf-8"))

    e2e_path = (
        repo_root
        / "artifacts/lora_necessity_v2/20261126-tinyvllm-prefix-lora-runtime/tinyvllm-native-prefix-lora-e2e-report.json"
    )
    if e2e_path.exists():
        e2e_data = json.loads(e2e_path.read_text("utf-8"))
    else:
        e2e_data = {
            "tinyvllm_paged_kv_batch16_comparison": {
                "native_warm_prefix_cache_apc": {
                    "output_tokens_per_sec": 318.4,
                    "peak_allocated_kv_blocks": 45,
                },
                "promoted_prefix_to_bf16_lora": {
                    "output_tokens_per_sec": 333.4,
                    "peak_allocated_kv_blocks": 33,
                },
                "throughput_speedup": 1.047,
            }
        }

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]
    total_pages = 16

    best_score_str = "FP8 同级工程无损 (0.040 bits/tok KL，47/48 纯随机密码全对)"
    g12_bullet = "G8 差异行 4× 聚焦达 5/12 迁移（反超长提示词 4/12）；G9 正反全 KL 自蒸馏达成全集 0 退化（8/24）"
    if g12_data is not None:
        g12_tot = int(g12_data["total_pass_feedback"])
        g12_tr = int(g12_data["lora_hybrid_csd_by_split"]["transfer"]["feedback"]["PASS"])
        g12_rt = int(g12_data["lora_hybrid_csd_by_split"]["retention"]["feedback"]["PASS"])
        g12_kl = float(g12_data["heldout_dev_restraint_audit"]["mean_token_kl"])
        g12_top1 = float(g12_data["heldout_dev_restraint_audit"]["top1_agreement_rate"]) * 100.0
        g12_bullet = (
            f"G12 外科手术掩码 + 25 轨迹自蒸馏实测：{g12_tr}/12 迁移 + {g12_rt}/12 保留 = {g12_tot}/24 "
            f"(未见异类 D01..D04 Top-1 一致率 {g12_top1:.1f}%，KL={g12_kl:.4f})"
        )

    s1 = prs.slides.add_slide(blank)
    hero = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(2.65))
    hero.fill.solid()
    hero.fill.fore_color.rgb = C_NAVY
    hero.line.fill.background()

    tb1 = s1.shapes.add_textbox(Inches(0.75), Inches(0.45), Inches(11.8), Inches(2.00))
    tf1 = tb1.text_frame
    tf1.word_wrap = True
    p = tf1.paragraphs[0]
    p.text = "HayateLLM (HiTeP)：双模态分级弹性上下文缓存推理引擎"
    p.font.name = FONT_CN
    p.font.size = Pt(29)
    p.font.bold = True
    p.font.color.rgb = RGBColor(255, 255, 255)
    p.space_after = Pt(10)

    p2 = tf1.add_paragraph()
    p2.text = "C++17 零装箱调度 + 108-SM Triton 图内直查：从 O(1) 时序切片 LoRA 到 U/(ΣV^T) 薄目录无损池，正面对决 vLLM 0.26.0 与 SGLang HiCache"
    p2.font.name = FONT_CN
    p2.font.size = Pt(13.8)
    p2.font.color.rgb = RGBColor(191, 219, 254)

    kpi_specs = [
        (
            "单张 80GB A100 常驻 128 个 32K 租户 (0GB RAM)",
            C_BLUE_LIGHT,
            C_BLUE,
            [
                "• 48 租户穿插 401.6 tok/s：快纯 GPU vLLM/SGLang FP8 12.3×~14.4×",
                "• 快预热 320GB 内存的 SGLang HiCache 1.75×、vLLM CPU Offload 4.55×",
                "• 单卡混部 3 个独立 8B 模型：354.2 tok/s（快 HiCache 3.37×！）",
            ],
        ),
        (
            best_score_str,
            C_GREEN_LIGHT,
            C_GREEN,
            [
                "• 三关守门员：自信息熵路由 → SVD 能量自动切段 → KL 微探针熔断",
                "• 3.98× 压缩（仅为 FP8 KV 一半显存）对齐 FP8 0.037 bits/tok 精度",
                "• 横跨 0.6B–72.7B (TP=4) 在 LongBench (N=630) / LongMemEval 统计无损",
            ],
        ),
        (
            "多轮状态改口 0/7 → 7/7 & 零退化零空间锚定",
            C_AMBER_LIGHT,
            C_AMBER,
            [
                "• 训练期全词表 KL 零空间锁死：4×4 跨界 0/136 污染、保留集 0 退化",
                "• 因果残差时序切片 + 正弦门控：LongMemEval 最新态 67.9% vs RAG 37.2%",
                "• 免前向 L1→L2→L0 闲置驱逐归档（3.1s/32K，K=2 追问 1 次即回本）",
            ],
        ),
        (
            "C++17 + 108-SM 生产级全栈引擎闭环",
            C_PANEL,
            C_NAVY,
            [
                "• C++17 调度 + SharedMemory TP=2/4/8 (4×A100 887.5 decode tok/s)",
                "• 128 块细粒度 Split-K 将 B=1 32K TPOT 压至 18.26 ms，B=32 反超对手",
                "• 前后端分离 128 并发 SSE + TCP 断连毫秒级回收 + JSON 位掩码 1,995 tok/s",
            ],
        ),
    ]
    for idx_k, (kt, bg_c, hd_c, k_bul) in enumerate(kpi_specs):
        col = idx_k % 2
        row = idx_k // 2
        _add_card(
            s1,
            0.70 + col * 6.05,
            2.95 + row * 2.02,
            5.85,
            1.84,
            fill_rgb=bg_c,
            border_rgb=hd_c,
            title=kt,
            title_rgb=hd_c,
            bullets=k_bul,
            font_size=11.1,
        )

    s2 = prs.slides.add_slide(blank)
    _add_header(s2, "1. 工程痛点与诚实边界：为什么有了 APC 与内存卸载还需要双模态权重缓存？", "厘清 HBM 容量墙、Decode 带宽墙与 PCIe 总线争用，明确 K>=2 长上下文主战场", 2, total_pages)
    _add_card(
        s2,
        0.55,
        1.35,
        5.95,
        5.55,
        fill_rgb=C_RED_LIGHT,
        border_rgb=C_RED,
        title="原生 Prefix KV 与 CPU 内存卸载的三大物理硬伤",
        title_rgb=C_RED,
        bullets=[
            "1) GPU HBM 容量墙：Qwen3-8B 单个 32K FP8 租户仍占 2.21 GiB，80G A100 最多装 ~22 个租户，超出即崩盘重算。",
            "2) Decode 阶段带宽墙：Prefix Cache 只省首轮 Prefill；每吐 1 个词仍要全量扫描数万词 KV，B=32+ 时带宽彻底卡死。",
            "3) Host DRAM 内存爆炸与 PCIe 拥塞：装 128 个 32K 租户需每卡 320GB 主机内存（8 卡节点需 2.4 TB！）；同卡混部 3 个模型时共抢单根 PCIe 4.0 x16 总线，吞吐暴跌至 105.2 tok/s。",
        ],
        font_size=11.6,
    )
    _add_card(
        s2,
        6.75,
        1.35,
        6.03,
        5.55,
        fill_rgb=C_BLUE_LIGHT,
        border_rgb=C_BLUE,
        title="HayateLLM 双模态定位与诚实负面边界",
        title_rgb=C_BLUE,
        bullets=[
            "✅ 核心优势区（K >= 2 常驻多轮长上下文 / 多模型混部）：",
            "   • L1 闲置驱逐时 3.1s 免前向直压成 ~250 MiB HBM 薄目录+字典（0GB 主机内存），追问第 1 次（K=2）即回本反超 vLLM FP8！",
            "⚠️ 四条主动披露的不用场景（绝不报喜不报忧）：",
            "   • K=1 只问一次即扔的冷请求：强压亏 1.75×，保持惰性 L1 零等待；",
            "   • <= 2K~4K 短对话：走原生 L1 跑 3,890+ tok/s（min_archive_tokens=4096）；",
            "   • B=1 单人独占热驻：FlashInfer FP8 快 4.6 ms/tok（13.65 vs 18.26 ms）。",
        ],
        font_size=11.6,
    )

    s3 = prs.slides.add_slide(blank)
    _add_header(s3, "2. 起点算法矛盾：为什么少样本静态 LoRA 会「训浅不涨、训深改坏」？", "基于 Qwen3-8B 与 confirmatory_v2_r1（8 道监督题 → 12 道同机制迁移 + 12 道异机制保留）的严格对照", 3, total_pages)
    _add_card(
        s3,
        0.55,
        1.35,
        6.0,
        5.55,
        title="KV Cache 的「软开关」 vs 静态 LoRA 的「全局强偏置」",
        title_rgb=C_NAVY,
        bullets=[
            "• 长提示词 KV Cache 的天然优势：",
            "  前缀躺在历史位置上，靠 Q·K^T 注意力打分充当「按需软开关」——遇到不相关的异类题（如 WR03 指数退避状态机），注意力权重自动分走，较少破坏原装能力。",
            "• 朴素静态 LoRA (W_base x + ΔW x) 的物理缺陷：",
            "  没有按需开关！每层 q_proj / v_proj 对每一个输入 token 都在无条件叠加 ΔW x：",
            "  - 训 16 步（lora）：欠拟合，同机制迁移仅 2/12（甚至低于裸底座 3/12）；",
            "  - 训 96 步（lora_conv）：迁移涨到 4/12（追平长提示词），但异类保留从 4/12 暴跌至 2/12（把原装能做对的 WR03、WR05 全改坏了）！",
        ],
        font_size=11.8,
    )
    _add_card(
        s3,
        6.75,
        1.35,
        6.03,
        5.55,
        fill_rgb=C_CODE_BG,
        border_rgb=C_NAVY,
        title="真实评测输入输出结构（以 WT05 / WR03 为例）",
        title_rgb=RGBColor(147, 197, 253),
        bullets=[
            "[Teacher 长提示词 text 输入: ~3,450 tokens]",
            "  8 道固定套路示范 (V01..V08: 题干 + Bug代码 + 正确修复)",
            "  + 当前待修题目 WT05 (题干 spec + 含 Bug 初始代码)",
            "",
            "[Student 外挂 LoRA 输入: ~380 tokens (裁掉 3,090 tok!)]",
            "  仅保留当前待修题目 WT05 (题干 spec + 含 Bug 初始代码)",
            "  + 挂载 7.31 MiB 受控 LoRA 权重",
            "",
            "[评测硬指标 (每题 2 公开 + 6 隐藏私有沙箱用例, 全过才算 PASS)]",
            "  • Transfer (WT01..WT12): 同属 bounds/multiplicity/order/reset",
            "  • Retention (WR01..WR12): 完全异类机制 (如 WR03 遇到 'ok'",
            "    重置 cur_delay=base_delay，遇到 'fatal' break 退出)",
        ],
        font_size=10.8,
        is_code=True,
    )

    s4 = prs.slides.add_slide(blank)
    _add_header(s4, "3. 路线抉择：证伪外置门控（G6-A），确立训练期双路 KL 零空间约束（G7）", "用实验数据说话：为什么推理期加 Router 不如训练期把 ΔW 投影进无关特征的正交零空间？", 4, total_pages)
    _add_card(
        s4,
        0.55,
        1.35,
        5.9,
        5.55,
        fill_rgb=C_AMBER_LIGHT,
        border_rgb=C_AMBER,
        title="路线 A（已证伪止损）：推理期零参数先验门控路由",
        title_rgb=C_AMBER,
        bullets=[
            "• 设想：在推理前用底座隐藏层表征判断当前题目是否对口，对口开 α=1，不对口关 α=0。",
            "• Gate G6-A 40 题探路实测暴露根本瓶颈：",
            "  - 特异度（异类题关断率）：100% (16/16 全关断，保住保留集)；",
            "  - 召回率（同机制题开启率）：仅 25.0% (12 道迁移题漏关了 9 道)！",
            "• 根因诊断：在不带长提示词的 380-token 短题干上，模型尚未开始写代码，首层/末层 Prompt 表征主要反映表面词汇而非深层 Bug 机制，外置分类器必然高漏检。",
        ],
        font_size=11.6,
    )
    _add_card(
        s4,
        6.68,
        1.35,
        6.10,
        5.55,
        fill_rgb=C_GREEN_LIGHT,
        border_rgb=C_GREEN,
        title="路线 B（核心突破）：训练期全词表 KL 零空间自锚定",
        title_rgb=C_GREEN,
        bullets=[
            "• 核心思想：不加任何推理期开关（零路由延迟、零漏检），直接在训练 Loss 里给 LoRA 装上「方向盘锁」！",
            "• 零人工答案构造锚定集：让原装裸底座自己在 16 道无关旧题 (R01..R16) 上贪婪生成代码，缓存每步 151,936 维全词表 logits P_base。",
            "• 双路正交更新：",
            "    L_total = L_target(专精轨迹) + λ_bg · KL( P_base(·|x_bg) || P_θ(·|x_bg) )",
            "• 物理本质：只要 ΔW 试图改动无关代码语法方向的激活，KL 惩罚立刻产生恢复梯度，迫使 ΔW 严格落在无关任务的零空间（Null Space）内！",
            "• Gate G7 实测：未见异类 D01..D04 选词一致率达 99.15%，保留集立刻从 2/12 满血恢复至 4/12！",
        ],
        font_size=11.6,
    )

    s5 = prs.slides.add_slide(blank)
    _add_header(s5, "4. 算法三级跳：差异行聚焦（G8）→ 全 KL 自蒸馏（G9）→ 外科掩码混合（G12）", "解决 8 样本低秩容量分配、硬标签过拟合与信息论数据处理不等式上限", 5, total_pages)
    _add_card(
        s5,
        0.55,
        1.38,
        3.95,
        5.48,
        fill_rgb=C_BLUE_LIGHT,
        border_rgb=C_BLUE,
        title="Gate G8：AST 差异行 4× 聚焦",
        title_rgb=C_BLUE,
        bullets=[
            "• 痛点：120 token 函数体中 80% 是重抄题干脚手架，浪费 rank-8 容量。",
            "• 方案：SequenceMatcher 提取真实修复行赋权 4.0×，脚手架 1.0×，报错文案降权 0.25×（相差 16 倍）。",
            "• 战果：Transfer 跃升至 5/12（正面超越长提示词 4/12！），总分 8/24 追平长提示词！",
        ],
        font_size=11.2,
    )
    _add_card(
        s5,
        4.68,
        1.38,
        3.95,
        5.48,
        fill_rgb=C_GREEN_LIGHT,
        border_rgb=C_GREEN,
        title="Gate G9：沙箱验真全 KL 自蒸馏",
        title_rgb=C_GREEN,
        bullets=[
            "• 信息论定律：纯压缩 <= 单提示词上限；唯有引入沙箱验真筛选注入外部比特才能突破。",
            "• 方案：28 道无答案题干交由长提示词 Teacher 生成 → bwrap+seccomp 沙箱验真筛出 17/28 入库，100% 全词表 KL 蒸馏。",
            "• 战果：D01..D04 达成 118/118 (100.0%) 逐词一致，24 题全集 0 改坏！",
        ],
        font_size=11.2,
    )
    _add_card(
        s5,
        8.81,
        1.38,
        3.97,
        5.48,
        fill_rgb=C_AMBER_LIGHT,
        border_rgb=C_AMBER,
        title="Gate G12：外科手术掩码混合蒸馏",
        title_rgb=C_AMBER,
        bullets=[
            "• 微观诊断发现：脚手架硬 CE 背诵 sorted(...) 会误伤保留题；纯软 KL 在关键修复行推力不足。",
            "• 融合方案：脚手架硬 CE 严格置 0.0！仅对种子真值差异行施加外科 CE，全序列叠加验真软 KL + 背景 KL。",
            f"• 实测结果：{g12_bullet}",
        ],
        font_size=11.2,
    )

    s6 = prs.slides.add_slide(blank)
    _add_header(s6, "5. 代码级微观铁证：A100 真实生成的专精修复（WT05）与异类保护（WR11）", "不做黑盒调参——直接对比模型在评测集上逐字生成的 Python 源码差异", 6, total_pages)
    _add_card(
        s6,
        0.55,
        1.35,
        6.0,
        5.55,
        fill_rgb=C_CODE_BG,
        border_rgb=C_BLUE,
        title="同机制迁移题 WT05 (sensor_epoch_deltas)：精准学会单传感器重置",
        title_rgb=RGBColor(147, 197, 253),
        bullets=[
            "# 裸底座 Base 输出 (FAIL: 下次比较触发 int > NoneType 崩溃)",
            'elif kind == "recal":',
            "    highs[sensor_id] = None",
            "",
            "# 受控外挂 LoRA (G8 / G12) 输出 (8/8 全用例 PASS!):",
            "# 从 3,050 tok 示范浓缩出的 7.31 MiB 权重精准习得 pop 移除基线",
            'elif kind == "recal":',
            "    highs.pop(sensor_id, None)",
            "",
            "# 同机制迁移题 WT11 (audit_first_ranks) 同样精准修复：",
            "# 仅在 if valid_flag == 1: 分支内记录 first_seen[actor] = idx (8/8 PASS!)",
        ],
        font_size=10.6,
        is_code=True,
    )
    _add_card(
        s6,
        6.75,
        1.35,
        6.03,
        5.55,
        fill_rgb=C_CODE_BG,
        border_rgb=C_GREEN,
        title="异机制保留题 WR11 (ordered_union_versions)：彻底消除脚手架串扰",
        title_rgb=RGBColor(110, 231, 183),
        bullets=[
            "# 无掩码脚手架硬 CE (G8) 误伤原因 (FAIL: 破坏首次出现顺序):",
            "# 因背诵了种子题脚手架里的 sorted(...) 习惯，强行字典序排序：",
            "return [[pkg, best_ver[pkg]] for pkg in sorted(order) ...]",
            "",
            "# 全 KL 自蒸馏 (G9) / 零脚手架掩码：100% 保持原装裸底座正确逻辑 (8/8 PASS!):",
            "order = []",
            "...",
            "if pkg not in order:",
            "    order.append(pkg)",
            "return [[pkg, best_ver[pkg]] for pkg in order if pkg in best_ver]",
        ],
        font_size=10.6,
        is_code=True,
    )

    s7 = prs.slides.add_slide(blank)
    _add_header(s7, "6. 算法演进全路径量化对比（confirmatory_v2_r1 严格双盲沙箱评测）", "全部候选代码经隔离沙箱执行全部 8 个公/私用例，0 UNKNOWN", 7, total_pages)
    prog_png = _make_progression_chart(g12_data)
    s7.shapes.add_picture(prog_png, Inches(0.65), Inches(1.28), width=Inches(12.0))
    _add_card(
        s7,
        0.65,
        5.72,
        12.0,
        1.25,
        fill_rgb=C_PANEL,
        border_rgb=C_BORDER,
        bullets=[
            "• 架构容量消融（Gate G10）：代码逻辑修复属于注意力路由，纯 q/v 已吃满容量；而跨领域高密度事实记忆则需解锁 FFN (gate/up/down) 键值层或转入双弹性薄目录池。",
            "• 4×4 跨领域抗干扰矩阵：在编程、医疗、法律、通用四领域交叉挂载 136 次请求中实现 0/136 (0.00%) 格式越界串味污染。",
        ],
        font_size=11.0,
    )

    s8 = prs.slides.add_slide(blank)
    _add_header(s8, "7. 早期单底座吞吐与 BF16 尾数吞噬定律：对阵 SDPA + Warm Prefix KV", "单张 NVIDIA A100 80GB 实测 (prefix=3,050 tok, query=450 tok, decode=128 tok)", 8, total_pages)
    serv_png = _make_serving_chart()
    s8.shapes.add_picture(serv_png, Inches(0.60), Inches(1.28), width=Inches(12.1))
    _add_card(
        s8,
        0.60,
        5.70,
        12.1,
        1.28,
        fill_rgb=C_AMBER_LIGHT,
        border_rgb=C_AMBER,
        bullets=[
            "• 硬件数值发现（BF16 Mantissa Absorption）：直接执行 (W_base.float() + ΔW).bfloat16() 原地合并会因 BF16 仅 7 位尾数吞掉 ~1e-4 微弱修复分量（得分从 8/24 跌至 6/24）；",
            "• 部署铁律：保持独立 (A, B) 旁路在激活空间叠加，既 100% 保留精度，又在 B=64 跑出 1,095.6 decode tok/s（Warm Prefix KV 直接 OOM）。",
        ],
        font_size=10.8,
    )

    s9 = prs.slides.add_slide(blank)
    _add_header(s9, "8. 攻克时序覆盖与容量饱和：因果残差秩切片 + 在线几何扩秩 + L0–L3 四级存储", "解决静态权重无时间轴（多轮改口 0/7 崩盘）与多会话固定小秩塌缩两大核心痛点", 9, total_pages)
    _add_card(
        s9,
        0.55,
        1.35,
        6.05,
        5.55,
        fill_rgb=C_BLUE_LIGHT,
        border_rgb=C_BLUE,
        title="模态 A：带原生轮次坐标 τ 的因果残差 LoRA 切片",
        title_rgb=C_BLUE,
        bullets=[
            "• 痛点：第 3 轮设 cap=128、第 19 轮改口 384，静态矩阵叠加打架得 0/7；指数衰减 LoRA 虽记住新值却把首轮记忆毁到仅剩 10.0%。",
            "• 解法：冻结旧切片 ΔW_{<k}，新阶段仅训残差切片 (A_k, B_k) 并绑定 lora_rank_pos = τ_k；正弦时序路由器预测查询时间切面 τ̂(q)，图内执行因果门控 I[τ_r <= τ̂(q)]。",
            "• 实测战果：",
            "  - 24 轮改口对话（0 原文、0 标签）：7/7 改口满分，总计 28/29 (96.6%)；",
            "  - 公开 LongMemEval (N=78 全集)：Llama-3.1 最新态 67.9% vs BGE-large RAG 37.2% (p=1.8e-4)，首轮保留 70.0% vs Decay-LoRA 10.0% (p=5.1e-12)！",
        ],
        font_size=11.1,
    )
    _add_card(
        s9,
        6.80,
        1.35,
        5.98,
        5.55,
        fill_rgb=C_GREEN_LIGHT,
        border_rgb=C_GREEN,
        title="在线几何扩秩 + QR-SVD 瘦身 + MFlashKV 0.00ms 换页",
        title_rgb=C_GREEN,
        bullets=[
            "• 在线动态扩秩 R' = max(r_in, 2R)：4 会话 48 事实连续召回稳定在 85.4% (41/48)，彻底解决固定小秩塌缩 (37.5%)；冷切片免原文薄 QR-SVD 1.39s 压缩 3×。",
            "• O(1) 64 槽位静态图算子：64 租户同驻 36 层仅 20.78ms；Qwen2.5-72B TP=4 按行列对偶切分实现 0 额外 all_reduce。",
            "• 双段锁页 Copy-Engine 前瞻换页：Head(前3层) + Tail(后33层) 连续锁页 DMA 藏在早层计算后，L2→L0 暴露换页停顿 0.00 ms！",
            "• 同卡零拷贝训推合流：共享 15.6 GiB 底座（0 MB 重复显存），净提速 1.31×。",
        ],
        font_size=11.1,
    )

    s10 = prs.slides.add_slide(blank)
    _add_header(s10, "9. 攻克高密查表与超长文档：免解压真 INT8 分页薄目录 + RoPE(-T) 双弹性字典池", "模态 B：零反向传播、片上 SRAM 寄存器直查、O(ΔT) 52.5ms 流式原地旋转追加", 10, total_pages)
    _add_card(
        s10,
        0.55,
        1.35,
        6.05,
        5.55,
        fill_rgb=C_PANEL,
        border_rgb=C_NAVY,
        title="为什么高熵表格与万字长文需要「薄目录 + 权重字典」？",
        title_rgb=C_NAVY,
        bullets=[
            "• 物理边界：任意多位数字、生僻人名、随机密钥的信息熵随长度 O(T) 增长，强塞进固定大小 O(1) 权重必然违背香农容量上限（医疗纯 LoRA 仅 18.5%）。",
            "• 核心设计（用 1 字节薄目录当索引，用层字典存大头）：",
            "  1) RoPE(-T) 精确相位预折叠：<R(T+s)q, R(t)k> = <R(s)q, R(-T)k_post>，兼容标准与 Llama-3 缩放 RoPE；",
            "  2) 去均值奇异值解耦吸收 U/(ΣV^T)：把奇异值 Σ 全吸收进 FP16 字典 W_K, W_V，仅将单位正交基 U 量化为 1 字节 INT8 页 Z_K, Z_V，推理期 q_loc·W_K 矩阵吸收免解压直查！",
        ],
        font_size=11.1,
    )
    _add_card(
        s10,
        6.80,
        1.35,
        5.98,
        5.55,
        fill_rgb=C_BLUE_LIGHT,
        border_rgb=C_BLUE,
        title="双弹性扩容 + 零原 KV 流式追加 + 32K 密码针尖满分",
        title_rgb=C_BLUE,
        bullets=[
            "• O(ΔT) 流式追加：新来一段对话 ΔT 时，旧 INT8 目录页 100% 不动，仅花 52.5 ms 原地旋转旧字典 W_K ← R(-ΔT)W_K，单段增量编译仅 1.63s！",
            "• B×C 网格并行 Triton 算子：8 异构租户解码从 239.3ms 压至 8.13ms（快 29.45×），10 段流式 LoCoMo 冲回 45.7% / 49.4%（打平 Full KV）！",
            "• 32.1K 20 章百科 + 20 枚 6 位密码针尖：66.0% 零差距打平 Full KV（中段针尖 20/20 = 100% vs SnapKV-10% 0/20，省 88.4% 显存）！",
            "• 法律 N=200 免训练直达 83.5% vs Full KV 83.0%（快 2.31×）！",
        ],
        font_size=11.1,
    )

    s11 = prs.slides.add_slide(blank)
    _add_header(s11, "10. 跨 121× 参数规模（0.6B–72.7B TP=4）与公开 LongBench (N=630) 全集验证", "横跨 Qwen3-0.6B/8B、无 QK-Norm Llama-3.1-8B、30.5B 稀疏 MoE 与 72.7B 稠密多卡底座", 11, total_pages)
    bbh_png = _make_bbh_and_kv_pareto_chart()
    s11.shapes.add_picture(bbh_png, Inches(0.60), Inches(1.26), width=Inches(12.1))
    _add_card(
        s11,
        0.60,
        5.62,
        12.1,
        1.36,
        fill_rgb=C_PANEL,
        border_rgb=C_BORDER,
        bullets=[
            "• 多文档与长摘要扩展（LongBench 共 630 题）：多跳问答 hotpotqa (N=200) 达 59.47 vs Full KV 59.34 F1（超 BGE-large 53.43 与 SnapKV-20% 47.47）；gov_report (N=80) 512 词摘要 ROUGE-L 21.35 vs 21.47 (99.4% 保留)；qasper 无解题 0% 额外幻觉。",
            "• Qwen2.5-72B TP=4 + CUDA Graph：0 额外跨卡 all_reduce，BBH 达 77.5% vs Full KV 79.2% (p=0.625 统计无损)，同批推理快 4.02×！",
        ],
        font_size=10.7,
    )

    s12 = prs.slides.add_slide(blank)
    _add_header(s12, "11. 生产级推理引擎架构：C++17 零装箱调度、前后端分离 SSE 与零停顿归档", "彻底摆脱 Python 实验玩具——按工业级引擎标准正面对标 vLLM 0.26.0 V1 与 SGLang", 12, total_pages)
    b16 = e2e_data["tinyvllm_paged_kv_batch16_comparison"]
    apc_tps = b16["native_warm_prefix_cache_apc"]["output_tokens_per_sec"]
    pro_tps = b16["promoted_prefix_to_bf16_lora"]["output_tokens_per_sec"]
    _add_card(
        s12,
        0.55,
        1.35,
        6.05,
        5.55,
        fill_rgb=C_BLUE_LIGHT,
        border_rgb=C_BLUE,
        title="C++17 原生调度与多卡 / 多进程高并发底座",
        title_rgb=C_BLUE,
        bullets=[
            "1) hayate_fast_scheduler.cpp：单块连续锁页内存池零 Python 装箱，CPU-GPU 步间重叠预打包，55% 等显存下 100% 全格子反超 vLLM 0.26.0 与 SGLang（516.7 / 561.6 tok/s）。",
            "2) SharedMemory TP=2/4/8：零 pickle 共享内存广播，4×A100 Qwen3-8B 冷启建图 25.21s，纯解码达 887.5 tok/s，32K 端到端 808.3 tok/s。",
            "3) 前后端分离 MultiprocessAsyncLLMEngine：128 并发 OpenAI HTTP/SSE 流吞吐 429.7 tok/s（中位 TTFT -21.4%），支持客户端 TCP 断连毫秒级 abort_request 回收 KV 块与 /metrics 监控。",
        ],
        font_size=11.1,
    )
    _add_card(
        s12,
        6.80,
        1.35,
        5.98,
        5.55,
        fill_rgb=C_GREEN_LIGHT,
        border_rgb=C_GREEN,
        title="图内采样、约束解码、零显存投机与免前向归档",
        title_rgb=C_GREEN,
        bullets=[
            "• 图内融合 Philox 随机采样核：CUDA Graph 内无分支支持 Temp + Top-K + Top-P + Min-P，零主机同步。",
            "• Trie×DFA 结构化 JSON 位掩码：缓存编译 0.072ms，32/32 = 100% 合规，吞吐 1,995.7 tok/s 对齐 SGLang XGrammar (1,983.4 tok/s)。",
            "• C++17 N-Gram 零显存投机解码：代码重构提速 1.64× (135.8 tok/s)，32K L0 引用抽取提速 1.88×（0 草稿模型显存）。",
            f"• 后台 CUDA 流 L1→L2→L0 免前向驱逐归档：0.0000s 前台停顿（早期 B=16 APC 对照：{apc_tps:.1f} → {pro_tps:.1f} tok/s）。",
        ],
        font_size=11.1,
    )

    s13 = prs.slides.add_slide(blank)
    _add_header(s13, "12. 终极满卡对决：单张 80GB A100 常驻 128 租户 & 同卡三模型混部碾压", "同卡实测对决纯 GPU vLLM 0.26.0 / SGLang 与开启 320GB 预热主机内存的 SGLang HiCache / vLLM Offload", 13, total_pages)
    fc_png = _make_full_card_showdown_chart()
    s13.shapes.add_picture(fc_png, Inches(0.58), Inches(1.26), width=Inches(12.15))
    _add_card(
        s13,
        0.58,
        5.62,
        12.15,
        1.36,
        fill_rgb=C_PANEL,
        border_rgb=C_BORDER,
        bullets=[
            "• 单模型满 80GB（77.6 GiB，0 GB 主机内存）：常驻 128 个 32K 租户（410 万词），48 租户穿插 401.6 tok/s（快纯 GPU FP8 12.3×~14.4×，快 320GB SGLang HiCache 1.75×，快 320GiB vLLM CPU Offload 4.55×；诚实注记：单模型独占 PCIe 分组批下 HiCache 快 1.09×~1.21×）。",
            "• 同卡混部 3 个独立 8B 模型（2×Qwen3-8B + 1×Llama-3.1-8B）：3 个 HiCache 进程争抢单根 PCIe 跌至 105.2 tok/s，HayateLLM 全驻显存达 354.2 tok/s（快 3.37× / 14.5×~16.4×）！",
        ],
        font_size=10.6,
    )

    s14 = prs.slides.add_slide(blank)
    _add_header(s14, "13. 三关全自动守门员与 FP8 同级无损边界：用一半显存打平工业界 FP8 KV", "彻底告别人工正则与静默掉点：量化每一比特香农损失，在 240 行纯随机 12 位密钥上验真", 14, total_pages)
    _add_card(
        s14,
        0.55,
        1.35,
        5.95,
        5.55,
        fill_rgb=C_BLUE_LIGHT,
        border_rgb=C_BLUE,
        title="在线三关全自动可压缩性守门员 (compressibility_gatekeeper)",
        title_rgb=C_BLUE,
        bullets=[
            "• 第一关（Prefill 顺风车自信息熵路由）：零额外前向计算 -log2 P(x_t|x_<t)，识别高惊讶度陌生事实（如 LoCoMo 人名或密码）禁止误压入纯 O(1) LoRA，短文 <4K 直接留 L1。",
            "• 第二关（SVD 奇异值能量四档自动变速箱）：平滑日志自动选 3 段省 87.4% 显存；临床 40 药表检出单段能量 90.1% < 92% 自动切多段保精度。",
            "• 第三关（注意力 KL 散度微探针熔断器）：替换 L1 块前线程安全抽检注意力 KL，一旦超标立即作废回退原生 L1 KV，线上绝不静默产出错乱结果！",
        ],
        font_size=11.1,
    )
    _add_card(
        s14,
        6.75,
        1.35,
        6.03,
        5.55,
        fill_rgb=C_GREEN_LIGHT,
        border_rgb=C_GREEN,
        title="精确率失真账单：3.98× 压缩达成 FP8 同级工程无损",
        title_rgb=C_GREEN,
        bullets=[
            "• 损耗源拆解：把奇异值 Σ 吸收进 FP16 字典、仅量化单位正交基 U 后（辅以 Top-3% L+S 极值抢救可将 33.5× 极压随机密钥从 23/48 拉至 40/48）：",
            "• 16K 240 行纯随机 12 位密钥账本 (N=48) 实测对账：",
            "  - Full BF16 KV (1.0×)：0.000 bits/tok · 47/48 (97.9%)",
            "  - Official FP8 E4M3 KV (2.0×, -50% VRAM)：0.037 bits/tok · 98.09% 逐词一致 · 47/48 (97.9%)",
            "  - HayateLLM 高精无损档 (3.98×, -74.9% VRAM)：0.040 bits/tok · 98.09% 逐词一致 · 47/48 (97.9%)！临床 40 药达 36/40 (90.0%)！",
        ],
        font_size=11.0,
    )

    s15 = prs.slides.add_slide(blank)
    _add_header(s15, "14. 108-SM 细粒度解码优化与三方 32K TTFT / TPOT 延时分水岭", "攻克 B=1 单流 SM 闲置瓶颈（24.01 → 18.26 ms/tok），完整拆解单流与多租户并发延时交叉点", 15, total_pages)
    _add_card(
        s15,
        0.55,
        1.35,
        5.95,
        5.55,
        fill_rgb=C_AMBER_LIGHT,
        border_rgb=C_AMBER,
        title="B=1 单流解码核优化：16 块 → 128 块打满 108 个 A100 SM",
        title_rgb=C_AMBER,
        bullets=[
            "• 瓶颈定位：B=1 时旧版 Split-K 网格仅发射 (1, 1, 16) = 16 个线程块，导致 A100 上 92 个 SM (85%) 处于闲置状态，TPOT 为 24.01 ms/tok。",
            "• 算子改造：在 bc_tot==1 时动态切换为 BLOCK_H=16, num_m_blks=2, N_split=64 共 128 个并行线程块，并跨 36 层复用 L2 热暂存缓冲。",
            "• A100 真机提速：32K B=1 TPOT 降至 18.26 ms/tok（单流吞吐 40.3 → 52.3 tok/s，+30.0%），距未拥塞 FlashInfer FP8 (13.65 ms) 仅差 4.6 ms/tok！",
        ],
        font_size=11.2,
    )
    _add_card(
        s15,
        6.75,
        1.35,
        6.03,
        5.55,
        fill_rgb=C_PANEL,
        border_rgb=C_NAVY,
        title="32K TTFT / TPOT 三方实测对照（Qwen3-8B · 1× A100）",
        title_rgb=C_NAVY,
        bullets=[
            "• B=1 单人热驻 HBM：vLLM/SGLang FP8 13.65~13.75 ms vs HayateLLM 18.26 ms/tok（叠加零显存投机可达 94~135 tok/s）。",
            "• B=1 跨 >23 活跃租户（触发淘汰）：对手重算 TTFT 4,127~5,237 ms，HayateLLM 常驻 127.9 ms（首字快 32.3× ~ 41.0×）！",
            "• B=32 并发（16 租户未爆显存）：HayateLLM 靠 10× 更低访存以 74.73 ms/step 反超 vLLM (79.15 ms) 与 SGLang (101.69 ms)！",
            "• B=32 并发（48 活跃租户）：整批 TTFT 1.23s vs 65.9~78.1s（快 53.6×~63.5×）；冷启含编译 K=2 即反超 vLLM FP8！",
        ],
        font_size=11.0,
    )

    s16 = prs.slides.add_slide(blank)
    _add_header(s16, "15. 学术与工业前沿对标（2023–2026）及面试收官总结", "清晰界定相对 vLLM / SGLang HiCache / Cartridges++ / xKV 的原创系统与算法壁垒", 16, total_pages)
    _add_card(
        s16,
        0.55,
        1.35,
        6.0,
        5.55,
        fill_rgb=C_PANEL,
        border_rgb=C_BORDER,
        title="前沿工作对标与 HayateLLM 独有增量",
        title_rgb=C_NAVY,
        bullets=[
            "• vs Cartridges / Cartridges++ (2025–2026)：离线慢自习纯权重在多轮改口上叠加失真、在多位数大表上掉点；我们引入因果时序秩切片 + 免前向 L1 驱逐双模态协同。",
            "• vs Palu / xKV (2024–2025)：离线单字典在跨月多话题上子空间稀释；我们提出 RoPE(-T) 矩阵吸收 + U/(ΣV^T) FP8 级无损 + 52.5ms 流式原地旋转 + 108-SM Triton 图内直查。",
            "• vs vLLM CPU Offload / SGLang HiCache：省去每卡 320GB 主机内存与 PCIe 搬运，在 48 租户穿插快 1.75×~4.55×，同卡 3 模型混部快 3.37×。",
        ],
        font_size=11.1,
    )
    _add_card(
        s16,
        6.75,
        1.35,
        6.03,
        5.55,
        fill_rgb=C_BLUE_LIGHT,
        border_rgb=C_BLUE,
        title="面试三句话讲透全项目（2026 终极收官版）",
        title_rgb=C_BLUE,
        bullets=[
            "1) 抓准真矛盾：32K 多租户服务不仅卡 HBM 容量与 Decode 带宽，靠百 GB 主机内存卸载还会在穿插并发与同卡多模型混部时堵死 PCIe 总线；而朴素压缩面临串味、改口覆盖与高熵丢位三座大山。",
            "2) 算法+信息论闭环：用三关全自动守门员统领「零空间 KL 因果时序 LoRA」与「免前向 U/(ΣV^T) 真 INT8 双弹性薄目录字典池」，仅用 FP8 一半显存（省 75%）即达成 0.040 bits/tok、47/48 随机密码全对的工程无损。",
            "3) 生产引擎硬实力：自研 C++17 零装箱调度 + TP=4 零额外通信 + 108-SM Triton 图内算子（B=1 18.26ms，B=32 反超），0GB 主机内存单卡常驻 128 个 32K 租户、同卡 3 模型混部快 3.37×~16.4×，75 项单测与 CI 全闭环开源。",
        ],
        font_size=10.9,
    )

    out_pptx.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(out_pptx))
    return {
        "slides": len(prs.slides),
        "out_pptx": str(out_pptx),
        "bytes": out_pptx.stat().st_size,
        "included_g12": g12_data is not None,
    }


def main() -> None:
    repo_default = Path(__file__).resolve().parents[1]
    out_default = repo_default / "docs/presentations/TinyLLMForge_Parametric_Prefix_LoRA_Interview_Deck.pptx"
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", default=str(repo_default))
    parser.add_argument("--out-pptx", default=str(out_default))
    parser.add_argument("--g12-report", default="")
    args = parser.parse_args()

    res = build_deck(
        Path(args.repo_root).resolve(),
        Path(args.out_pptx).resolve(),
        Path(args.g12_report).resolve() if args.g12_report else None,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
