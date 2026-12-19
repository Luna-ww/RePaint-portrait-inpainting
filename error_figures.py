"""用真实 results.json 和结果 PNG 生成新增的定量误差图。

产出：
  fig_error_paired.png       基线与 RePaint 的 8 组配对误差
  fig_error_maps.png         缺失区域绝对误差热图
  fig_domain_metrics.png     生成 / FFHQ / SDXL 三种来源的逐案例分布
  fig_semantic_masks.png     两组手工语义掩码示意
  fig_semantic_results.png   语义遮挡修复结果
  fig_resample_stability.png image_01_band 上 r=1 与 r=4 的三种子对照
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
import numpy as np
from PIL import Image, ImageDraw

import run_experiments as rx

ROOT = rx.ROOT
FIGDIR = ROOT / "docx" / "figures"
RESULTS = json.loads((ROOT / "outputs" / "repaint" / "results.json").read_text(encoding="utf-8"))
RUNS = RESULTS["runs"]

plt.rcParams["font.family"] = ["Noto Sans SC", "Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 110
SAVE_DPI = 180

COL_BASE = "#D97757"
COL_REPAINT = "#2979B8"
COL_GEN = "#2A9D8F"
COL_FFHQ = "#457B9D"
COL_SDXL = "#E76F51"


def save(fig, name):
    FIGDIR.mkdir(parents=True, exist_ok=True)
    path = FIGDIR / name
    fig.savefig(path, dpi=SAVE_DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("saved", path.relative_to(ROOT))


def load_rgb(path):
    return np.array(Image.open(path).convert("RGB"))


def reference_of(rec):
    if rec["ref_kind"] == "gen":
        return rx.load_gen_reference(rec["ref_key"])
    return rx.load_raw_reference(rec["ref_key"])


def mask_of(rec):
    return rx.make_known_mask(rec["mask"], rec.get("ref_key"))


def prediction_of(key):
    return load_rgb(ROOT / RUNS[key]["output_path"])


def plain_axes(ax, grid_axis="x"):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis=grid_axis, color="#D9DEE3", linewidth=0.7, alpha=0.8)
    ax.set_axisbelow(True)


def fig_error_paired():
    """8 个同图同掩码案例：基线 -> RePaint 的配对点线图。"""
    ids = [(ref, mask) for ref in ["image_00", "image_01", "image_02", "image_03"]
           for mask in ["center", "band"]]
    base_keys = [f"baseline_paste/{ref}_{mask}" for ref, mask in ids]
    rep_keys = [f"base_repaint/{ref}_{mask}" for ref, mask in ids]
    y = np.arange(len(ids))
    metrics = [
        ("missing_mae", "缺损区 MAE ↓", "MAE（像素值 0–255）"),
        ("missing_psnr", "缺损区 PSNR ↑", "PSNR / dB"),
        ("missing_ssim", "缺损区 SSIM ↑", "SSIM"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(11.2, 5.6), sharey=True)
    for ax, (metric, heading, xlabel) in zip(axes, metrics):
        bv = np.array([RUNS[k][metric] for k in base_keys], dtype=float)
        rv = np.array([RUNS[k][metric] for k in rep_keys], dtype=float)
        for i in y:
            ax.plot([bv[i], rv[i]], [i, i], color="#7A8793", lw=1.6, zorder=1)
        ax.scatter(bv, y, s=48, color=COL_BASE, edgecolor="white", linewidth=0.6,
                   label="先生成再贴回", zorder=3)
        ax.scatter(rv, y, s=52, marker="D", color=COL_REPAINT, edgecolor="white", linewidth=0.6,
                   label="基础 RePaint（r=1）", zorder=4)
        ax.axvline(np.mean(bv), color=COL_BASE, ls="--", lw=1, alpha=0.7)
        ax.axvline(np.mean(rv), color=COL_REPAINT, ls="--", lw=1, alpha=0.7)
        ax.set_title(heading, fontsize=11, pad=9)
        ax.set_xlabel(xlabel, fontsize=9.5)
        plain_axes(ax)
        if metric == "missing_mae":
            ax.set_yticks(y)
            ax.set_yticklabels([f"{ref} · {'中央' if mask == 'center' else '横条'}" for ref, mask in ids],
                               fontsize=9)
            ax.invert_yaxis()
        lo, hi = min(bv.min(), rv.min()), max(bv.max(), rv.max())
        pad = 0.08 * (hi - lo)
        ax.set_xlim(lo - pad, hi + pad)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.01))
    fig.suptitle("8 个配对案例：逐步回注在全部案例中把缺失区域拉回参考人像", fontsize=13, y=1.045)
    fig.tight_layout()
    save(fig, "fig_error_paired.png")


def fig_error_maps():
    """参考图、遮挡输入、预测与缺失区绝对误差热图。"""
    rows = [
        ("base_repaint/image_02_band", "同源生成 · 横条恢复较好"),
        ("base_repaint/image_00_center", "同源生成 · 中央遮挡"),
        ("raw_sources/real_ffhq_04_center", "真实 FFHQ · 身份偏移"),
        ("raw_sources/synthetic_02_center", "SDXL 合成 · 明显失败"),
    ]
    fig, axes = plt.subplots(len(rows), 4, figsize=(9.2, 2.35 * len(rows)))
    image = None
    for row, (key, row_label) in enumerate(rows):
        rec = RUNS[key]
        ref = reference_of(rec)
        known = mask_of(rec)
        pred = prediction_of(key)
        observed = rx.make_observed(ref, known, noise_sigma=rec.get("noise_sigma", 0.0),
                                    noise_seed=rec.get("noise_seed", 0))
        err = np.abs(pred.astype(float) - ref.astype(float)).mean(axis=2)
        err_show = np.where(known == 0, err, np.nan)
        panels = [ref, observed, pred]
        for col, arr in enumerate(panels):
            ax = axes[row, col]
            ax.imshow(arr)
            ax.set_xticks([]); ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
            if row == 0:
                ax.set_title(["参考图", "遮挡输入", "RePaint 结果"][col], fontsize=10, pad=5)
        image = axes[row, 3].imshow(err_show, cmap="magma", vmin=0, vmax=160)
        axes[row, 3].set_xticks([]); axes[row, 3].set_yticks([])
        for spine in axes[row, 3].spines.values():
            spine.set_visible(False)
        if row == 0:
            axes[row, 3].set_title("缺失区 |误差| 热图", fontsize=10, pad=5)
        axes[row, 0].set_ylabel(row_label, fontsize=9)
        axes[row, 2].set_title(
            f"PSNR {rec['missing_psnr']:.1f} dB · SSIM {rec['missing_ssim']:.2f}",
            fontsize=8.5, pad=3)
    cbar = fig.colorbar(image, ax=axes[:, 3], fraction=0.055, pad=0.04)
    cbar.set_label("RGB 平均绝对误差（0–255；色标上限 160）", fontsize=8.5)
    cbar.ax.tick_params(labelsize=8)
    fig.subplots_adjust(wspace=0.08, hspace=0.18)
    save(fig, "fig_error_maps.png")


def fig_domain_metrics():
    """三种来源、两种遮挡的逐案例分布；点比均值柱更适合展示小样本。"""
    specs = [
        ("模型生成", COL_GEN,
         [f"base_repaint/image_{i:02d}_{m}" for i in range(4) for m in ["center", "band"]], "o"),
        ("FFHQ 真实", COL_FFHQ,
         [f"raw_sources/real_ffhq_{i:02d}_{m}" for i in range(1, 6) for m in ["center", "band"]], "s"),
        ("SDXL 合成", COL_SDXL,
         [f"raw_sources/synthetic_{i:02d}_{m}" for i in range(1, 6) for m in ["center", "band"]], "^"),
    ]
    metrics = [
        ("missing_psnr", "缺损区 PSNR ↑", "PSNR / dB", (8, 26)),
        ("missing_ssim", "缺损区 SSIM ↑", "SSIM", (0.15, 0.80)),
        ("missing_mae", "缺损区 MAE ↓", "MAE（像素值）", (8, 65)),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(11.6, 4.1))
    labels = ["生成\n中央", "FFHQ\n中央", "SDXL\n中央", "生成\n横条", "FFHQ\n横条", "SDXL\n横条"]
    for ax, (metric, title, ylabel, ylim) in zip(axes, metrics):
        for col, (name, color, keys, marker) in enumerate(specs):
            for offset, mask in enumerate(["center", "band"]):
                vals = [RUNS[k][metric] for k in keys if RUNS[k]["mask"] == mask and k in RUNS]
                x0 = offset * 3 + col
                jitter = np.linspace(-0.13, 0.13, len(vals)) if len(vals) > 1 else np.array([0.0])
                ax.scatter(x0 + jitter, vals, s=42, color=color, marker=marker,
                           edgecolor="white", linewidth=0.55, alpha=0.92, zorder=3)
                mean = float(np.mean(vals))
                ax.hlines(mean, x0 - 0.23, x0 + 0.23, color="#263238", lw=1.8, zorder=4)
        ax.set_xticks(range(6)); ax.set_xticklabels(labels, fontsize=8.8)
        ax.set_ylim(*ylim); ax.set_ylabel(ylabel, fontsize=9)
        ax.set_title(title, fontsize=11, pad=8)
        ax.axvline(3.0, color="#AAB2BA", ls=":", lw=1)
        plain_axes(ax, grid_axis="y")
    fig.suptitle("图片来源与遮挡类型：每个点是单独案例，横线是组内均值", fontsize=12.5, y=1.01)
    fig.tight_layout()
    save(fig, "fig_domain_metrics.png")


def fig_semantic_masks():
    """两组手工核对的语义掩码：底图减淡，红色为缺失部位。"""
    masks = ["one_eye", "nose", "mouth"]
    labels = ["单侧眼部区域", "鼻子", "嘴巴"]
    refs = [("image_00", "generated_00.png"), ("image_02", "generated_02.png")]
    fig, axes = plt.subplots(2, 3, figsize=(7.4, 5.4))
    for row, (ref_name, filename) in enumerate(refs):
        rgb = np.array(Image.open(ROOT / "outputs" / filename).convert("RGB"))
        for col, (mask_name, label) in enumerate(zip(masks, labels)):
            known = rx.make_known_mask(mask_name, ref_name)
            shown = (rgb.astype(float) * 0.45 + 135).clip(0, 255).astype(np.uint8)
            shown[known == 0] = (220, 45, 45)
            ax = axes[row, col]
            ax.imshow(shown)
            ax.set_xticks([]); ax.set_yticks([])
            for spine in ax.spines.values(): spine.set_visible(False)
            ratio = float((known == 0).mean() * 100)
            ax.set_title(f"{label} · 缺失 {ratio:.2f}%", fontsize=9.2, pad=4)
        axes[row, 0].set_ylabel("image_00" if row == 0 else "image_02", fontsize=10)
    fig.suptitle("手工核对后的语义遮挡：三块面积均约 3.1%", fontsize=12, y=1.01)
    fig.tight_layout()
    save(fig, "fig_semantic_masks.png")


def fig_semantic_results():
    cases = [(ref, mask) for ref in ["image_00", "image_02"] for mask in ["one_eye", "nose", "mouth"]]
    labels = {"one_eye": "单侧眼部", "nose": "鼻子", "mouth": "嘴巴"}
    fig, axes = plt.subplots(2, 3, figsize=(7.5, 5.5))
    for ax, (ref, mask) in zip(axes.ravel(), cases):
        key = f"semantic_masks/{ref}_{mask}"
        rec = RUNS[key]
        ax.imshow(prediction_of(key))
        ax.set_xticks([]); ax.set_yticks([])
        for spine in ax.spines.values(): spine.set_visible(False)
        ax.set_title(f"{ref} · {labels[mask]}\nPSNR {rec['missing_psnr']:.1f} · SSIM {rec['missing_ssim']:.2f}",
                     fontsize=8.8, pad=4)
    fig.suptitle("语义部位遮挡（基础 RePaint，r=1，缺失面积约 3.1%）", fontsize=12, y=1.01)
    fig.tight_layout()
    fig.subplots_adjust(hspace=0.38)
    save(fig, "fig_semantic_results.png")


def fig_resample_stability():
    keys = {
        1: {1000: "resample_stability/image_01_band_r1_s1000",
            1001: "base_repaint/image_01_band",
            1002: "resample_stability/image_01_band_r1_s1002"},
        4: {1000: "resample_stability/image_01_band_r4_s1000",
            1001: "resample_r4/image_01_band",
            1002: "resample_stability/image_01_band_r4_s1002"},
    }
    seeds = [1000, 1001, 1002]
    metrics = [("missing_psnr", "PSNR ↑", "PSNR / dB"),
               ("missing_ssim", "SSIM ↑", "SSIM"),
               ("elapsed_sec", "耗时（越低越快）", "秒 / 张")]
    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.5))
    for ax, (metric, title, ylabel) in zip(axes, metrics):
        v1 = [RUNS[keys[1][s]][metric] for s in seeds]
        v4 = [RUNS[keys[4][s]][metric] for s in seeds]
        for i in range(len(seeds)):
            ax.plot([i, i], [v1[i], v4[i]], color="#89939C", lw=1.3, zorder=1)
        ax.scatter(range(3), v1, s=58, color=COL_REPAINT, label="r=1", zorder=3)
        ax.scatter(range(3), v4, s=64, marker="s", color=COL_BASE, label="r=4", zorder=3)
        ax.axhline(np.mean(v1), color=COL_REPAINT, ls="--", lw=1, alpha=0.65)
        ax.axhline(np.mean(v4), color=COL_BASE, ls="--", lw=1, alpha=0.65)
        ax.set_xticks(range(3)); ax.set_xticklabels([f"seed={s}" for s in seeds], fontsize=8.5)
        ax.set_title(title, fontsize=10.5); ax.set_ylabel(ylabel, fontsize=9)
        plain_axes(ax, grid_axis="y")
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle("image_01 横条遮挡：重采样 r=4 的收益是否跨种子稳定", fontsize=11.8, y=1.02)
    fig.tight_layout()
    save(fig, "fig_resample_stability.png")


if __name__ == "__main__":
    fig_error_paired()
    fig_error_maps()
    fig_domain_metrics()
    fig_semantic_masks()
    fig_semantic_results()
    fig_resample_stability()
