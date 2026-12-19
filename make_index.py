"""生成 outputs/README.md：把所有图片、遮挡样例、各组修复结果的路径和指标整理成一份索引。

数据来源：outputs/repaint/results.json + run_experiments.py 中的掩码/实验定义。
所有路径都写成相对于项目根目录的形式。重新整理后重跑本脚本即可刷新索引。
"""

import json
from pathlib import Path

import run_experiments as rx

ROOT = rx.ROOT
RESULTS = ROOT / "outputs" / "repaint" / "results.json"

MASK_NOTES = {
    "center": "中央方块（Notebook 模板）",
    "band": "横条，盖住双眼一带（Notebook 模板）",
    "small": "中央小方块",
    "large": "中央大方块",
    "side": "偏左方框",
    "eyes": "只盖双眼的细横条",
}

GROUP_NOTES = {
    "base_repaint": ("基础 RePaint（r=1，不重采样）", "4 张生成人像 × center/band，seed=1000+图片序号"),
    "baseline_paste": ("对照：先生成再贴回", "无条件生成一张新人脸后直接贴回可见像素，不看上下文"),
    "seeds": ("随机种子对照（r=1）", "image_00_center 与 image_02_band 各换 4 个种子"),
    "seeds_masks": ("遮挡面积 × 多种子补充（r=1）", "image_00 的 small / large 遮挡再各跑 seed=1001..1003"),
    "masks": ("遮挡位置与面积（r=1）", "image_00、image_02 的 small / large / side / eyes 遮挡"),
    "visible_noise": ("可见区域带噪（r=1）", "可见像素加高斯噪声，σ=10/25/50（0..255 像素值单位）"),
    "raw_sources": ("图片来源变化（r=1）", "5 张 FFHQ 真实人像 + 5 张 SDXL 合成人像 × center/band"),
    "resample_r2": ("重采样 r=2", "jump_length=10，每段走 2 遍，image_00..03 × center"),
    "resample_r4": ("重采样 r=4", "jump_length=10，image_00_center 与 image_01_band"),
    "resample_r10": ("重采样 r=10", "jump_length=10，image_00_center"),
    "semantic_masks": ("语义部位精细遮挡（r=1）", "image_00、image_02 各做单侧眼部、鼻子、嘴巴；手工商定，均约 3.1%"),
    "resample_stability": ("重采样稳定性补充", "image_01_band 的 r=1/r=4 各补 seed=1000、1002；与已有 seed=1001 合成三种子对照"),
}
GROUP_ORDER = list(GROUP_NOTES)

IMAGE_SOURCES = []
for i in range(4):
    IMAGE_SOURCES.append((f"image_{i:02d}", f"模型生成人像（Notebook 第 3 节，seed={20261205 + i}）",
                          f"outputs/generated_{i:02d}.png"))
for i in range(1, 6):
    IMAGE_SOURCES.append((f"real_ffhq_{i:02d}", f"FFHQ 真实人像（原始文件 data/raw/real_ffhq_{i:02d}.png）",
                          f"data/processed/real_ffhq_{i:02d}_256.png"))
for i in range(1, 6):
    IMAGE_SOURCES.append((f"synthetic_{i:02d}", f"SDXL 合成人像（原始文件 data/raw/synthetic_{i:02d}.jpg）",
                          f"data/processed/synthetic_{i:02d}_256.png"))


def image_of(rec):
    return rec["ref_key"]


def condition_of(rec):
    bits = []
    if rec["method"] == "generate_then_paste":
        bits.append("先生成再贴回")
        bits.append(f"seed={rec['seed']}")
    else:
        r = rec["jump_n_sample"]
        bits.append("RePaint r=1" if r == 1 else f"RePaint r={r}（jump_length={rec['jump_length']}）")
        bits.append(f"seed={rec['seed']}")
    if rec.get("noise_sigma", 0):
        bits.append(f"可见区噪声 σ={rec['noise_sigma']}")
    return "，".join(bits)


def main():
    runs = json.loads(RESULTS.read_text(encoding="utf-8"))["runs"]
    L = []
    add = L.append

    add("# outputs 目录导览\n")
    add("> 本文件由 `make_index.py` 根据 `outputs/repaint/results.json` 自动生成；重新运行 `python make_index.py` 可刷新。"
        "所有路径都相对于项目根目录。\n")

    add("## 1. 目录结构\n")
    add("```text\n"
        "data/\n"
        "├─ raw/                               10 张 1024×1024 原始下载文件（5 FFHQ 真实 + 5 SDXL 合成），不改动\n"
        "└─ processed/                         10 张外部图的 256×256 完整参考图：<name>_256.png\n"
        "outputs/\n"
        "├─ generated_00.png .. generated_03.png   4 张模型生成人像（256×256 完整参考图，Notebook 第 3 节输出）\n"
        "├─ occlusion_examples/                28 组遮挡样例（14 张图 × center/band），命名规则见第 2 节\n"
        "├─ repaint/\n"
        f"│   ├─ results.json                   {len(runs)} 次运行的全部记录（参数 + 指标 + 耗时 + 显存 + 结果图路径）\n"
        "│   ├─ <group>/<case_id>.png          各组修复结果图，见第 4、5 节\n"
        "│   └─ process/                       过程快照：image_00_center（seed=1000）走到各噪声档时的画布\n"
        "├─ logs/                              运行日志（4 个）\n"
        "├─ backup/                            修改 notebook 前的备份\n"
        "└─ README.md                          本文件\n"
        "docx/\n"
        "├─ report.tex / report.pdf            报告\n"
        "└─ figures/                           报告插图（由 make_figures.py 生成）\n"
        "```\n")

    add("## 2. 14 张图片的编号与路径\n")
    add("统一编号 `id` 共 14 个。对任意 `id` 和任意遮挡 `mask`（`center` 或 `band`）：\n")
    add("```text\n"
        "完整参考图（遮挡样例里的一份）  outputs/occlusion_examples/<id>_<mask>_reference.png\n"
        "遮挡后的输入图（算法实际看到的） outputs/occlusion_examples/<id>_<mask>_observed.png\n"
        "掩码（白=可见 1，黑=缺损 0）    outputs/occlusion_examples/<id>_<mask>_known_mask.png\n"
        "```\n")
    add("例如 `image_00` + `center`：\n")
    add("```text\n"
        "outputs/occlusion_examples/image_00_center_reference.png\n"
        "outputs/occlusion_examples/image_00_center_observed.png\n"
        "outputs/occlusion_examples/image_00_center_known_mask.png\n"
        "```\n")
    add("| 编号 id | 来源 | 完整参考图（256×256，canonical 路径） |\n| --- | --- | --- |")
    for image_id, source, full_path in IMAGE_SOURCES:
        add(f"| `{image_id}` | {source} | `{full_path}` |")
    add("")
    add("说明：4 张生成人像的完整参考图 `outputs/generated_0X.png` 与 "
        "`outputs/occlusion_examples/image_0X_<mask>_reference.png` 内容相同；外部图片的 `data/processed/<name>_256.png` "
        "与 `outputs/occlusion_examples/<name>_<mask>_reference.png` 内容相同，后者只是按样例命名多存了一份，方便直接对照。"
        "`prepare_examples.py` 可一键重建以上全部样例文件。\n")

    add("## 3. 六种通用遮挡模板与语义遮挡\n")
    add("掩码约定与 Notebook 一致：**1=可见，0=缺损**；掩码图白色为可见、黑色为缺损；observed 图的缺损处填灰色占位 127。\n")
    add("| 掩码名 | 说明 | 缺损像素框（行, 列，左闭右开） | 缺损像素数 | 缺失比例 |\n| --- | --- | --- | ---: | ---: |")
    for name, note in MASK_NOTES.items():
        r0, r1, c0, c1 = rx.MASK_BOXES[name]
        count = (r1 - r0) * (c1 - c0)
        add(f"| `{name}` | {note} | 行 {r0}:{r1}，列 {c0}:{c1} | {count:,} | {count / 65536 * 100:.2f}% |")
    add("")
    add("语义遮挡由 `SEMANTIC_MASK_BOXES` 按图片手工核对，三块面积都约 2048 像素（3.1%）：\n")
    add("| 图片 | 掩码名 | 意义 | 缺损像素框（行, 列，左闭右开） | 缺失比例 |\n| --- | --- | --- | --- | ---: |")
    semantic_notes = {"one_eye": "画面右侧眼部区域（含眼睑周边）", "nose": "鼻子", "mouth": "嘴巴与邻近口周"}
    for ref in ["image_00", "image_02"]:
        for name in ["one_eye", "nose", "mouth"]:
            r0, r1, c0, c1 = rx.SEMANTIC_MASK_BOXES[ref][name]
            count = (r1 - r0) * (c1 - c0)
            add(f"| `{ref}` | `{name}` | {semantic_notes[name]} | 行 {r0}:{r1}，列 {c0}:{c1} | {count / 65536 * 100:.2f}% |")
    add("")

    add("## 4. 实验组与结果图命名\n")
    add("修复结果统一存放在 `outputs/repaint/<group>/<case_id>.png`，`case_id` 以图片编号 `id` 开头，后面跟遮挡名及可选后缀。\n")
    add("| 实验组目录 | 含义 | 条件 | 运行次数 |\n| --- | --- | --- | ---: |")
    for g in GROUP_ORDER:
        items = [r for r in runs.values() if r["group"] == g]
        label, cond = GROUP_NOTES[g]
        add(f"| `outputs/repaint/{g}/` | {label} | {cond} | {len(items)} |")
    add("")
    add("命名示例：\n"
        "- `outputs/repaint/base_repaint/image_00_center.png`：基础 RePaint 修复 `image_00` 的中央遮挡\n"
        "- `outputs/repaint/resample_r4/image_00_center.png`：同一输入改用重采样 r=4\n"
        "- `outputs/repaint/seeds/image_00_center_s1002.png`：同输入只把种子换成 1002\n"
        "- `outputs/repaint/masks/image_00_large.png`：`image_00` 换成大面积遮挡\n"
        "- `outputs/repaint/visible_noise/image_00_center_noise025.png`：可见区加 σ=25 的噪声\n"
        "- `outputs/repaint/raw_sources/real_ffhq_03_band.png`：真实 FFHQ 照片 + 横条遮挡\n"
        "- `outputs/repaint/semantic_masks/image_00_nose.png`：`image_00` 的鼻子语义遮挡\n"
        "- `outputs/repaint/resample_stability/image_01_band_r4_s1000.png`：重采样 r=4、seed=1000\n")
    add(f"总计 {len(runs)} 次运行；`results.json` 中每个字段都有记录：参数（`method`、`mask`、`seed`、`steps`、`jump_length`、`jump_n_sample`、`noise_sigma` 等）、"
        "指标（`missing_mae` / `missing_rmse` / `missing_psnr` / `missing_ssim` 只在缺损区统计，"
        "`visible_max_abs_diff` / `visible_mean_abs_diff` / `visible_changed_ratio` 对照输入图的可见区）、"
        "开销（`elapsed_sec`、`model_calls`、`peak_mem_mb`）以及结果图路径与 SHA-256。\n")

    add("## 5. 全部运行明细（按实验组）\n")
    for g in GROUP_ORDER:
        items = sorted([r for r in runs.values() if r["group"] == g],
                       key=lambda r: list(runs.keys()).index(r["key"]))
        add(f"### `{g}` — {GROUP_NOTES[g][0]}（{len(items)} 次）\n")
        add("遮挡图与掩码路径按第 2 节规则由 `<id>` 和遮挡名拼出。\n")
        add("| 结果图路径 | 图片 | 遮挡 | 条件 | PSNR↑ | SSIM↑ | MAE↓ | 可见区最大差 | 耗时(s) |\n"
            "| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |")
        for r in items:
            add(f"| `{r['output_path']}` | `{r['ref_key']}` | {r['mask']} | {condition_of(r)} | "
                f"{r['missing_psnr']:.2f} | {r['missing_ssim']:.4f} | {r['missing_mae']:.2f} | "
                f"{r['visible_max_abs_diff']} | {r['elapsed_sec']:.1f} |")
        add("")

    add("## 6. 其它文件\n")
    add("- `outputs/repaint/process/step_249.png … step_000.png, final.png`：`image_00_center`、seed=1000 在采样途中各个档位截下的画布（`meta.json` 说明档位含义）。\n"
        "- `outputs/logs/`：正式批量与过程快照的运行日志；本次补充的语义遮挡、重采样稳定性也写入同一 `results.json`。\n"
        "- `outputs/backup/portrait-inpainting.ipynb`：写入第 5 节之前的工作 notebook 备份。\n"
        "- `docx/figures/`：报告插图（`fig_route.png`、`fig_process.png`、`fig_compare.png`、`fig_main_all.png`、"
        "`fig_masks.png`、`fig_seeds.png`、`fig_resample.png`、`fig_real_ffhq.png`、`fig_synthetic.png`、`fig_noise.png`，"
        "以及新增的配对误差图、误差热图、来源分布图、语义遮挡图与重采样稳定性图）。\n")

    out = ROOT / "outputs" / "README.md"
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("wrote", out.relative_to(ROOT), f"({len(runs)} runs listed)")


if __name__ == "__main__":
    main()
