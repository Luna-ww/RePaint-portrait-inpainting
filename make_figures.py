"""根据 outputs/repaint/ 里的真实结果生成报告用的全部插图（写入 docx/figures/）。

用法：python make_figures.py            # 生成全部
      python make_figures.py masks      # 只生成某几张
"""

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

import repaint
import run_experiments as rx

ROOT = rx.ROOT
FIGDIR = ROOT / "docx" / "figures"
PROCESS_DIR = ROOT / "outputs" / "repaint" / "process"

plt.rcParams["font.family"] = ["Noto Sans SC", "Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 110
SAVE_DPI = 170

RESULTS = json.loads((ROOT / "outputs" / "repaint" / "results.json").read_text(encoding="utf-8"))
RUNS = RESULTS["runs"]


# ---------------------------------------------------------------------------
# 小工具
# ---------------------------------------------------------------------------

def load_rgb(path):
    return np.array(Image.open(path).convert("RGB"))


def pred(key):
    return load_rgb(ROOT / RUNS[key]["output_path"])


def ref_of(key_or_record):
    rec = RUNS[key_or_record] if isinstance(key_or_record, str) else key_or_record
    if rec["ref_kind"] == "gen":
        return rx.load_gen_reference(rec["ref_key"])
    return rx.load_raw_reference(rec["ref_key"])


def mask_of(key_or_record):
    rec = RUNS[key_or_record] if isinstance(key_or_record, str) else key_or_record
    return rx.make_known_mask(rec["mask"], rec.get("ref_key"))


def obs_of(key_or_record):
    rec = RUNS[key_or_record] if isinstance(key_or_record, str) else key_or_record
    return rx.make_observed(ref_of(rec), mask_of(rec),
                            noise_sigma=rec.get("noise_sigma", 0.0),
                            noise_seed=rec.get("noise_seed", 0))


def m(key):
    rec = RUNS[key]
    return rec["missing_psnr"], rec["missing_ssim"], rec["missing_mae"]


def show(ax, image, title=None, title_size=9, pad=3, cmap=None, vmin=None, vmax=None):
    ax.imshow(image, cmap=cmap, vmin=vmin, vmax=vmax)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    if title:
        ax.set_title(title, fontsize=title_size, pad=pad)


def save(fig, name):
    FIGDIR.mkdir(parents=True, exist_ok=True)
    path = FIGDIR / name
    fig.savefig(path, dpi=SAVE_DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("saved", path.relative_to(ROOT))


# ---------------------------------------------------------------------------
# 图 1：采样路线示意（r=1 与 r=2）
# ---------------------------------------------------------------------------

def fig_route():
    steps = rx.STEPS
    full_betas = np.linspace(0.0001, 0.02, 1000, dtype=np.float64)
    full_alpha_bar = np.cumprod(1 - full_betas)
    times = np.round(np.linspace(0, 999, steps)).astype(int)
    alpha_bar = full_alpha_bar[times]

    def alpha_of(level):
        return 1.0 if level < 0 else alpha_bar[level]

    def height_of(level):
        # 纵轴用 log10(alpha_bar)：0 是干净图像，数值越小噪声越大（约 -4.4 是几乎纯噪声）。
        return float(np.log10(alpha_of(level)))

    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.2))
    for ax, r, tag in [(axes[0], 1, "(a) 不重采样 r=1"), (axes[1], 2, "(b) 重采样 r=2")]:
        path = repaint.build_repaint_path(steps, rx.DEFAULT_JUMP_LENGTH, r)
        level = steps - 1
        xs, ys = [0], [height_of(level)]
        calls = 0
        up_segments = []
        for action in path:
            if action[0] == "up":
                _, lo, hi = action
                y_before = height_of(level)
                level = hi
                y_after = height_of(level)
                up_segments.append((calls, y_before, y_after))
                xs.append(calls)
                ys.append(y_after)
            else:
                _, i = action
                level = i - 1
                calls += 1
                xs.append(calls)
                ys.append(height_of(level))
        ax.plot(xs, ys, color="#1b6ca8", lw=1.8, zorder=2)
        for x_up, y0, y1 in up_segments:
            ax.plot([x_up, x_up], [y0, y1], color="#d95f02", lw=1.8, ls="--", zorder=3)
        ax.set_xlim(0, calls)
        ax.set_ylim(-4.8, 0.35)
        ax.set_xlabel("模型调用次数", fontsize=9)
        ax.set_yticks([-4, -3, -2, -1, 0])
        ax.set_yticklabels(["-4\n(很吵)", "-3", "-2", "-1", "0\n(干净)"], fontsize=8)
        ax.set_title(f"{tag}：共调用 {calls} 次", fontsize=10)
        ax.grid(alpha=0.25, lw=0.5)
    axes[0].set_ylabel("噪声档位（对数刻度，越小越吵）", fontsize=9)
    axes[0].annotate("一路向下：每一步都把可见像素\n加噪到同一档后拼回去", xy=(150, -2.9),
                     xytext=(20, -4.3), fontsize=8.5,
                     arrowprops=dict(arrowstyle="->", color="#333333", lw=0.8))
    axes[1].annotate("每走 10 步，加噪退回本段起点（橙色虚线），\n再把这 10 步重走一遍", xy=(63, -2.8),
                     xytext=(175, -3.9), fontsize=8.5,
                     arrowprops=dict(arrowstyle="->", color="#d95f02", lw=0.9))
    fig.tight_layout()
    save(fig, "fig_route.png")


# ---------------------------------------------------------------------------
# 图 2：中间过程快照
# ---------------------------------------------------------------------------

def fig_process():
    meta = json.loads((PROCESS_DIR / "meta.json").read_text(encoding="utf-8"))
    levels = meta["levels"]
    steps = meta["steps"]
    fig, axes = plt.subplots(2, 4, figsize=(7.4, 4.0))
    for ax, level in zip(axes.flat, levels):
        image = load_rgb(PROCESS_DIR / f"step_{level:03d}.png")
        calls = steps - level
        show(ax, image, f"第 {calls} 次调用后", title_size=9)
    # 第 8 格放文字说明
    ax = axes.flat[-1]
    ax.axis("off")
    ax.text(0.02, 0.95,
            "每一格里：\n"
            "· 可见区域是原图被加噪到\n"
            "  当前档位的样子，越往后\n"
            "  越清晰；\n"
            "· 中间方块由模型一步步\n"
            "  从噪声生成出来。\n"
            "最后一格与主实验结果逐\n"
            "像素相同（同一随机种子）。",
            va="top", ha="left", fontsize=8.6, linespacing=1.5)
    fig.tight_layout()
    save(fig, "fig_process.png")


# ---------------------------------------------------------------------------
# 图 3：先生成再贴回 vs RePaint
# ---------------------------------------------------------------------------

def fig_compare():
    cases = [("image_00_center", "image_00 + 中央遮挡"), ("image_01_band", "image_01 + 横条遮挡")]
    fig, axes = plt.subplots(2, 4, figsize=(8.2, 4.3))
    for row, (case, row_label) in enumerate(cases):
        paste_key = f"baseline_paste/{case}"
        repaint_key = f"base_repaint/{case}"
        show(axes[row, 0], ref_of(repaint_key), f"{row_label}\n参考图")
        show(axes[row, 1], obs_of(repaint_key), "遮挡后的输入图")
        p, s, a = m(paste_key)
        show(axes[row, 2], pred(paste_key), f"先生成再贴回\nPSNR {p:.1f} dB · SSIM {s:.2f}")
        p, s, a = m(repaint_key)
        show(axes[row, 3], pred(repaint_key), f"RePaint r=1\nPSNR {p:.1f} dB · SSIM {s:.2f}")
    fig.tight_layout()
    save(fig, "fig_compare.png")


# ---------------------------------------------------------------------------
# 图 4：全部 8 个主实验样例
# ---------------------------------------------------------------------------

def fig_main_all():
    fig, axes = plt.subplots(4, 3, figsize=(6.2, 8.2))
    for row in range(4):
        show(axes[row, 0], rx.load_gen_reference(row), f"image_{row:02d} 参考图" if row == 0 else f"image_{row:02d}")
        for col, mask in enumerate(["center", "band"], start=1):
            key = f"base_repaint/image_{row:02d}_{mask}"
            p, s, a = m(key)
            name = "中央方块" if mask == "center" else "横条"
            show(axes[row, col], pred(key), f"{name}：PSNR {p:.1f}，SSIM {s:.2f}")
    fig.tight_layout()
    save(fig, "fig_main_all.png")


# ---------------------------------------------------------------------------
# 图 5：不同遮挡（位置 / 面积）
# ---------------------------------------------------------------------------

def fig_masks():
    mask_order = ["small", "eyes", "band", "side", "center", "large"]
    fig, axes = plt.subplots(3, 6, figsize=(9.2, 4.9))
    for col, mask in enumerate(mask_order):
        known = rx.make_known_mask(mask)
        ratio = float((known == 0).mean() * 100)
        show(axes[0, col], (known * 255).astype(np.uint8), None, cmap="gray", vmin=0, vmax=255)
        axes[0, col].set_title(f"{mask}（缺 {ratio:.1f}%）\n白=可见，黑=缺损", fontsize=9, pad=3)
        for row, ref in [(1, "image_00"), (2, "image_02")]:
            key = f"masks/{ref}_{mask}" if mask not in ("center", "band") else f"base_repaint/{ref}_{mask}"
            p, s, a = m(key)
            show(axes[row, col], pred(key), f"PSNR {p:.1f}\nSSIM {s:.2f}", title_size=8)
    for row, label in [(0, "遮挡示意"), (1, "image_00 修复"), (2, "image_02 修复")]:
        axes[row, 0].set_ylabel(label, fontsize=10)
    fig.tight_layout()
    save(fig, "fig_masks.png")


# ---------------------------------------------------------------------------
# 图 6：不同随机种子
# ---------------------------------------------------------------------------

def seed_preds(case):
    if case == "image_00_center":
        return {s: pred(f"seeds/image_00_center_s{s}") for s in [1000, 1001, 1002, 1003]}
    return {
        1000: pred("seeds/image_02_band_s1000"),
        1001: pred("seeds/image_02_band_s1001"),
        1002: pred("base_repaint/image_02_band"),
        1003: pred("seeds/image_02_band_s1003"),
    }


def fig_seeds():
    fig, axes = plt.subplots(2, 5, figsize=(9.4, 4.3))
    for row, (case, label) in enumerate([("image_00_center", "image_00 中央遮挡"), ("image_02_band", "image_02 横条遮挡")]):
        images = seed_preds(case)
        known = mask_of(f"base_repaint/{case}")
        for col, seed in enumerate([1000, 1001, 1002, 1003]):
            show(axes[row, col], images[seed], f"seed={seed}" if row == 0 else "", title_size=9)
        stack = np.stack([images[s].astype(np.float32) for s in [1000, 1001, 1002, 1003]])
        std_map = stack.std(axis=0).mean(axis=2)
        vis = np.where(known > 0, 0.0, std_map)
        axes[row, 4].imshow(vis, cmap="magma", vmin=0, vmax=60)
        axes[row, 4].set_xticks([]); axes[row, 4].set_yticks([])
        axes[row, 4].set_title(f"4 个结果的像素标准差\n缺损区平均 {vis[known == 0].mean():.1f} / 255", fontsize=8.5)
        axes[row, 0].set_ylabel(label, fontsize=10)
    fig.tight_layout()
    save(fig, "fig_seeds.png")


# ---------------------------------------------------------------------------
# 图 7：重采样 r 的对比（含边界放大）
# ---------------------------------------------------------------------------

def fig_resample():
    r_keys = {1: "base_repaint/image_00_center", 2: "resample_r2/image_00_center",
              4: "resample_r4/image_00_center", 10: "resample_r10/image_00_center"}
    band_keys = {1: "base_repaint/image_01_band", 4: "resample_r4/image_01_band"}
    fig, axes = plt.subplots(3, 4, figsize=(7.8, 6.1))
    # 第一行：image_00_center 各 r 的全图
    for col, r in enumerate([1, 2, 4, 10]):
        key = r_keys[r]
        rec = RUNS[key]
        p, s, a = m(key)
        show(axes[0, col], pred(key), f"r={r}｜{rec['elapsed_sec']:.0f} 秒\nPSNR {p:.1f}，SSIM {s:.2f}", title_size=8.5)
    axes[0, 0].set_ylabel("image_00 中央遮挡\n全图", fontsize=9.5)
    # 第二行：image_00_center 边界放大（裁出上方拐角附近 72×72 再放大）
    y0, y1, x0, x1 = 48, 120, 48, 120
    for col, r in enumerate([1, 2, 4, 10]):
        crop = pred(r_keys[r])[y0:y1, x0:x1]
        show(axes[1, col], crop, None)
    axes[1, 0].set_ylabel("同一位置放大\n（方块左上角边界）", fontsize=9.5)
    # 第三行：image_01_band 的 r=1 与 r=4，以及参考图对照
    for col, (r, key) in enumerate([(1, band_keys[1]), (4, band_keys[4])]):
        rec = RUNS[key]
        p, s, a = m(key)
        show(axes[2, col], pred(key), f"image_01 横条 r={r}｜{rec['elapsed_sec']:.0f} 秒\nPSNR {p:.1f}，SSIM {s:.2f}", title_size=8.5)
    axes[2, 2].axis("off"); axes[2, 3].axis("off")
    axes[2, 0].set_ylabel("image_01 横条遮挡\n全图", fontsize=9.5)
    fig.tight_layout()
    save(fig, "fig_resample.png")


# ---------------------------------------------------------------------------
# 图 8：图片来源变化（data/raw：真实 FFHQ 照片 / SDXL 合成人像）
# ---------------------------------------------------------------------------

def _source_figure(names, out_name):
    fig, axes = plt.subplots(len(names), 3, figsize=(5.6, 1.95 * len(names)))
    for row, name in enumerate(names):
        center_key = f"raw_sources/{name}_center"
        band_key = f"raw_sources/{name}_band"
        show(axes[row, 0], ref_of(center_key), name if row > 0 else f"{name}\n（参考图）", title_size=9)
        p, s, a = m(center_key)
        show(axes[row, 1], pred(center_key),
             f"中央遮挡：PSNR {p:.1f}，SSIM {s:.2f}" if row == 0 else f"PSNR {p:.1f}，SSIM {s:.2f}",
             title_size=8.5)
        if band_key in RUNS:
            p, s, a = m(band_key)
            show(axes[row, 2], pred(band_key),
                 f"横条遮挡：PSNR {p:.1f}，SSIM {s:.2f}" if row == 0 else f"PSNR {p:.1f}，SSIM {s:.2f}",
                 title_size=8.5)
        else:
            axes[row, 2].axis("off")
            axes[row, 2].text(0.5, 0.5, "（未做横条遮挡）", ha="center", va="center", fontsize=8.5, color="#777777")
    fig.tight_layout()
    save(fig, out_name)


def fig_real():
    _source_figure(["real_ffhq_01", "real_ffhq_02", "real_ffhq_03", "real_ffhq_04", "real_ffhq_05"],
                   "fig_real_ffhq.png")


def fig_synthetic():
    _source_figure(["synthetic_01", "synthetic_02", "synthetic_03", "synthetic_04", "synthetic_05"],
                   "fig_synthetic.png")


# ---------------------------------------------------------------------------
# 图 9：可见区域带噪
# ---------------------------------------------------------------------------

def fig_noise():
    cases = [("visible_noise/image_00_center_noise010", "image_00 中央遮挡，σ=10（约 4%）"),
             ("visible_noise/image_00_center_noise025", "image_00 中央遮挡，σ=25（约 10%）"),
             ("visible_noise/image_00_center_noise050", "image_00 中央遮挡，σ=50（约 20%）"),
             ("visible_noise/image_02_band_noise025", "image_02 横条遮挡，σ=25（约 10%）")]
    fig, axes = plt.subplots(4, 2, figsize=(3.9, 7.4))
    for row, (key, label) in enumerate(cases):
        p, s, a = m(key)
        show(axes[row, 0], obs_of(key), f"{label}\n算法看到的带噪输入" if True else None, title_size=8.3)
        show(axes[row, 1], pred(key), f"RePaint 结果\nPSNR {p:.1f}，SSIM {s:.2f}", title_size=8.3)
    fig.tight_layout()
    save(fig, "fig_noise.png")


ALL_FIGURES = {
    "route": fig_route, "process": fig_process, "compare": fig_compare, "main_all": fig_main_all,
    "masks": fig_masks, "seeds": fig_seeds, "resample": fig_resample, "real": fig_real,
    "synthetic": fig_synthetic, "noise": fig_noise,
}


if __name__ == "__main__":
    names = sys.argv[1:] or list(ALL_FIGURES)
    for name in names:
        ALL_FIGURES[name]()
