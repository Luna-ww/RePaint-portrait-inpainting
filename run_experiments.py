"""批量跑 RePaint 修复实验，把每张结果图和数值指标保存到 outputs/repaint/。

用法：
    python run_experiments.py                      # 跑全部实验组
    python run_experiments.py --groups base_repaint,seeds
    python run_experiments.py --smoke              # 只用 20 步快速检查流程
    python run_experiments.py --force              # 忽略已有记录重新跑

模型、make_schedule、sample 直接取自课程 Notebook 的代码单元，
不在本脚本里重复定义，保证和 Notebook 用的是同一份实现。
"""

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps

import evaluation
import repaint

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)

RESULT_DIR = ROOT / "outputs" / "repaint"
RESULT_JSON = RESULT_DIR / "results.json"
STEPS = 250
DEFAULT_JUMP_LENGTH = 10


# ---------------------------------------------------------------------------
# 从 Notebook 取出模型与工具函数
# ---------------------------------------------------------------------------

def load_notebook_environment(notebook_path="portrait-inpainting.ipynb"):
    """执行 Notebook 里“定义模型 / 加载权重 / 准备日程 / 无条件采样”的代码单元。"""
    import nbformat
    nb = nbformat.read(ROOT / notebook_path, as_version=4)
    namespace = {"__name__": "__main__"}
    # 单元格编号见 Notebook：2=环境与路径，4=UNet 定义，6=加载模型，8=make_schedule，10=sample
    for cell_index in [2, 4, 6, 8, 10]:
        source = nb.cells[cell_index]["source"]
        exec(compile(source, f"{notebook_path}[cell {cell_index}]", "exec"), namespace)
    return namespace


# ---------------------------------------------------------------------------
# 参考图与掩码
# ---------------------------------------------------------------------------

def load_gen_reference(ref):
    """Notebook 第 3 节模型生成的人像（outputs/generated_0X.png）。

    ref 可以写数字 0..3，也可以写统一编号 "image_00".."image_03"。
    """
    index = int(ref.split("_")[1]) if isinstance(ref, str) else int(ref)
    path = ROOT / "outputs" / f"generated_{index:02d}.png"
    return np.array(Image.open(path).convert("RGB"))


def load_raw_reference(name, size=256):
    """data/raw 下的公开人像，按 Notebook 的做法缩放/居中裁成 256×256。

    目录里有两类文件（见 data/raw/README.md）：
    - real_ffhq_01..05.png：FFHQ 真人照片（1024×1024，PNG）；
    - synthetic_01..05.jpg：Stable Diffusion XL 生成的合成人像（1024×1024，JPEG）。
    这里只在内存里缩放成 256×256 交给模型，不改动 data/raw 中的原始文件。
    """
    if name.startswith("real_ffhq"):
        path = ROOT / "data" / "raw" / f"{name}.png"
    elif name.startswith("synthetic"):
        path = ROOT / "data" / "raw" / f"{name}.jpg"
    else:
        raise FileNotFoundError(f"未知的图片名称：{name}")
    if not path.is_file():
        raise FileNotFoundError(f"找不到图片：{path}")
    with Image.open(path) as source:
        rgb = ImageOps.exif_transpose(source).convert("RGB")
        return np.array(ImageOps.fit(rgb, (size, size), method=Image.Resampling.LANCZOS))


MASK_BOXES = {
    # 名称: (行起, 行止, 列起, 列止)，方框内为缺损区域（掩码 0）
    "center": (72, 184, 72, 184),   # 模板：中央 112×112，缺 19.14%
    "band": (88, 144, 32, 224),     # 模板：横条 56×192，缺 16.41%（盖住双眼一带）
    "small": (96, 160, 96, 160),    # 中央 64×64，缺 6.25%
    "large": (48, 208, 48, 208),    # 中央 160×160，缺 39.06%
    "side": (64, 176, 24, 120),     # 偏左方框 112×96，缺 16.41%（只盖住一侧眼睛和脸颊）
    "eyes": (96, 128, 56, 200),     # 只盖双眼的细横条 32×144，缺 7.03%
}

# 手工核对生成图后定义的两组“语义部位”掩码：(行起, 行止, 列起, 列止)。
# 三块面积均约 2048 像素（3.1%）：眼睛/嘴巴为 64×32，鼻子为 48×43。
# 所有图片仍可继续使用上面的通用固定掩码；这里只让语义实验使用更贴合人脸的标注。
SEMANTIC_MASK_BOXES = {
    "image_00": {
        "one_eye": (100, 132, 128, 192),  # 画面右侧眼及眼睑周边，2048 px
        "nose": (128, 171, 104, 152),     # 鼻梁下段、鼻尖和鼻翼，2064 px
        "mouth": (174, 206, 92, 156),     # 上下唇、嘴角及邻近口周，2048 px
    },
    "image_02": {
        "one_eye": (100, 132, 128, 192),  # 同样取画面右侧眼及眼睑周边，2048 px
        "nose": (128, 171, 104, 152),     # 鼻梁下段、鼻尖和鼻翼，2064 px
        "mouth": (174, 206, 94, 158),     # 上下唇、嘴角及邻近口周，2048 px
    },
}


def make_known_mask(name, reference=None):
    """返回 256×256 的 known_mask；1 可见、0 缺损。

    通用矩形遮挡只按名称查找；手工语义遮挡还要求 reference（如 image_00），
    因为不同图片的五官位置并不完全相同。
    """
    if name in MASK_BOXES:
        box = MASK_BOXES[name]
    elif reference is not None and name in SEMANTIC_MASK_BOXES.get(reference, {}):
        box = SEMANTIC_MASK_BOXES[reference][name]
    else:
        raise KeyError(f"未知遮挡：reference={reference!r}, mask={name!r}")
    mask = np.ones((256, 256), dtype=np.float32)
    mask[box[0]:box[1], box[2]:box[3]] = 0
    return mask


def make_observed(reference, known_mask, noise_sigma=0.0, noise_seed=0):
    """拼出修复算法真正看到的输入图：可见像素来自参考图，缺损位置填灰色占位。

    若 noise_sigma>0，先在可见像素上叠加高斯噪声；noise_sigma 是标准差，
    单位就是 0..255 的像素值（例如 25 表示约 10% 的噪声强度），
    用来模拟“可见部分本身也不太干净”的情况。
    """
    observed = np.array(reference, dtype=np.float32)
    if noise_sigma > 0:
        rng = np.random.default_rng(noise_seed)
        observed = observed + rng.normal(0.0, noise_sigma, size=observed.shape)
        observed = observed.round().clip(0, 255)
    observed = observed.astype(np.uint8)
    observed[known_mask == 0] = 127
    return observed


# ---------------------------------------------------------------------------
# 实验清单
# ---------------------------------------------------------------------------

def build_cases(steps=STEPS):
    """返回 {组名: [case, ...]}，每个 case 描述一次独立运行。"""
    cases = {}

    def add(group, case_id, ref_kind, ref_key, mask, method, **params):
        case = {
            "group": group, "case_id": case_id, "ref_kind": ref_kind, "ref_key": ref_key,
            "mask": mask, "method": method, "steps": steps,
        }
        case.update(params)
        cases.setdefault(group, []).append(case)

    gen = ["image_00", "image_01", "image_02", "image_03"]

    # 1) 对照：无条件生成一张新人脸，再把可见像素贴回去（完全不看上下文）
    for idx, ref in enumerate(gen):
        for mask in ["center", "band"]:
            add("baseline_paste", f"{ref}_{mask}", "gen", ref, mask, "generate_then_paste",
                seed=20270000 + idx * 2 + ["center", "band"].index(mask))

    # 2) 基础 RePaint（r=1，不重采样）：4 张生成人像 × 2 种模板遮挡
    for idx, ref in enumerate(gen):
        for mask in ["center", "band"]:
            add("base_repaint", f"{ref}_{mask}", "gen", ref, mask, "repaint",
                seed=1000 + idx, jump_length=DEFAULT_JUMP_LENGTH, jump_n_sample=1)

    # 3) 重采样 r=2：4 张生成人像 × 中央遮挡
    for idx, ref in enumerate(gen):
        add("resample_r2", f"{ref}_center", "gen", ref, "center", "repaint",
            seed=1000 + idx, jump_length=DEFAULT_JUMP_LENGTH, jump_n_sample=2)

    # 4) 重采样 r=4：一个方块遮挡 + 一个横条遮挡
    for idx, ref, mask in [(0, "image_00", "center"), (1, "image_01", "band")]:
        add("resample_r4", f"{ref}_{mask}", "gen", ref, mask, "repaint",
            seed=1000 + idx, jump_length=DEFAULT_JUMP_LENGTH, jump_n_sample=4)

    # 5) 重采样 r=10：只做一个样例，观察继续加大重采样的收益与代价
    add("resample_r10", "image_00_center", "gen", "image_00", "center", "repaint",
        seed=1000, jump_length=DEFAULT_JUMP_LENGTH, jump_n_sample=10)

    # 6) 随机种子：固定输入与配置，只换种子
    #    image_00_center 的 seed=1000 在 base_repaint 里已经跑过，这里再跑一次核对是否逐像素一致。
    for seed in [1000, 1001, 1002, 1003]:
        add("seeds", f"image_00_center_s{seed}", "gen", "image_00", "center", "repaint",
            seed=seed, jump_length=DEFAULT_JUMP_LENGTH, jump_n_sample=1)
    for seed in [1000, 1001, 1003]:  # seed=1002 与 base_repaint/image_02_band 相同
        add("seeds", f"image_02_band_s{seed}", "gen", "image_02", "band", "repaint",
            seed=seed, jump_length=DEFAULT_JUMP_LENGTH, jump_n_sample=1)

    # 7) 遮挡位置与面积：image_00、image_02 上各试 4 种新遮挡（center / band 已有）
    for idx, ref in [(0, "image_00"), (2, "image_02")]:
        for mask in ["small", "large", "side", "eyes"]:
            add("masks", f"{ref}_{mask}", "gen", ref, mask, "repaint",
                seed=1000 + idx, jump_length=DEFAULT_JUMP_LENGTH, jump_n_sample=1)

    # 8) 可见区域带噪：在可见像素上加标准差 σ = 10 / 25 / 50 的高斯噪声
    #    （单位是 0..255 的像素值，分别约等于满幅的 4% / 10% / 20%）
    for idx, ref, mask, sigma in [(0, "image_00", "center", 10), (0, "image_00", "center", 25),
                                  (0, "image_00", "center", 50), (2, "image_02", "band", 25)]:
        tag = f"{int(sigma):03d}"
        add("visible_noise", f"{ref}_{mask}_noise{tag}", "gen", ref, mask, "repaint",
            seed=1000 + idx, jump_length=DEFAULT_JUMP_LENGTH, jump_n_sample=1,
            noise_sigma=sigma, noise_seed=5000 + idx * 10 + int(sigma))

    # 9) 图片来源变化：data/raw 下的两类公开人像
    #    9a) 真实照片：FFHQ 真人（NVIDIA FFHQ，对齐裁剪 1024×1024）5 张 × 中央遮挡，
    #        其中 3 张再加做横条遮挡（含两位戴眼镜者，观察先验如何处理眼镜）
    real_names = ["real_ffhq_01", "real_ffhq_02", "real_ffhq_03", "real_ffhq_04", "real_ffhq_05"]
    for idx, name in enumerate(real_names):
        for mask in ["center", "band"]:
            add("raw_sources", f"{name}_{mask}", "raw", name, mask, "repaint",
                seed=1000 + idx, jump_length=DEFAULT_JUMP_LENGTH, jump_n_sample=1)
    #    9b) AI 合成照片：SDXL 生成的 synthetic_01..05（构图/质感与真实照片不同）
    synthetic_names = ["synthetic_01", "synthetic_02", "synthetic_03", "synthetic_04", "synthetic_05"]
    for idx, name in enumerate(synthetic_names):
        for mask in ["center", "band"]:
            add("raw_sources", f"{name}_{mask}", "raw", name, mask, "repaint",
                seed=1000 + idx, jump_length=DEFAULT_JUMP_LENGTH, jump_n_sample=1)

    # 10) 遮挡面积与不确定性：image_00 上对 small / large 各换 4 个种子
    #     （seed=1000 的结果已经在 masks 组里，这里只补 1001..1003）
    for mask in ["small", "large"]:
        for seed in [1001, 1002, 1003]:
            add("seeds_masks", f"image_00_{mask}_s{seed}", "gen", "image_00", mask, "repaint",
                seed=seed, jump_length=DEFAULT_JUMP_LENGTH, jump_n_sample=1)

    # 11) 语义部位的精细遮挡：在两张图上各遮一个眼部区域、鼻子或嘴巴。
    #     三块面积都约 2048 像素，尽量把“遮了哪里”与“遮了多大”分开。
    for idx, ref in [(0, "image_00"), (2, "image_02")]:
        for mask in ["one_eye", "nose", "mouth"]:
            add("semantic_masks", f"{ref}_{mask}", "gen", ref, mask, "repaint",
                seed=1000 + idx, jump_length=DEFAULT_JUMP_LENGTH, jump_n_sample=1)

    # 12) 重采样稳定性：选此前 r=4 明显改善的 image_01_band（seed=1001 已有），
    #     再对 r=1 和 r=4 各补两个种子，形成同输入的 3 个种子对照。
    for r in [1, 4]:
        for seed in [1000, 1002]:
            add("resample_stability", f"image_01_band_r{r}_s{seed}", "gen", "image_01", "band",
                "repaint", seed=seed, jump_length=DEFAULT_JUMP_LENGTH, jump_n_sample=r)

    return cases


GROUP_ORDER = ["base_repaint", "baseline_paste", "seeds", "masks", "visible_noise",
               "raw_sources", "resample_r2", "resample_r4", "resample_r10", "seeds_masks",
               "semantic_masks", "resample_stability"]


# ---------------------------------------------------------------------------
# 运行一次实验
# ---------------------------------------------------------------------------

def file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run_case(case, env, schedule):
    device = env["DEVICE"]
    model = env["model"]
    reference = load_gen_reference(case["ref_key"]) if case["ref_kind"] == "gen" \
        else load_raw_reference(case["ref_key"])
    known_mask = make_known_mask(case["mask"], case.get("ref_key"))
    observed = make_observed(
        reference, known_mask,
        noise_sigma=case.get("noise_sigma", 0.0), noise_seed=case.get("noise_seed", 0),
    )

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    if case["method"] == "generate_then_paste":
        generated = env["sample"](model, count=1, steps=case["steps"], seed=case["seed"], device=device)
        prediction = repaint.paste_visible(repaint.tensor_to_uint8(generated.cpu()), observed, known_mask)
        model_calls = case["steps"]
    else:
        prediction = repaint.repaint(
            model, observed, known_mask, schedule, seed=case["seed"], device=device,
            jump_length=case["jump_length"], jump_n_sample=case["jump_n_sample"],
        )
        model_calls = case["steps"] * case["jump_n_sample"]
    if device == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    peak_mb = torch.cuda.max_memory_allocated() / 1e6 if device == "cuda" else 0.0

    out_dir = RESULT_DIR / case["group"]
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{case['case_id']}.png"
    Image.fromarray(prediction).save(out_path)

    metrics = {}
    metrics.update(evaluation.visible_error(prediction, observed, known_mask))
    metrics.update(evaluation.missing_metrics(prediction, reference, known_mask))

    record = dict(case)
    record.update({
        "observed_noise_sigma": case.get("noise_sigma", 0.0),
        "elapsed_sec": round(elapsed, 2),
        "model_calls": model_calls,
        "peak_mem_mb": round(peak_mb, 1),
        "output_path": str(out_path.relative_to(ROOT)).replace("\\", "/"),
        "output_sha256": file_sha256(out_path),
        **metrics,
    })
    return record


def load_results():
    if RESULT_JSON.exists():
        return json.loads(RESULT_JSON.read_text(encoding="utf-8"))
    return {"meta": {}, "runs": {}}


def save_results(results):
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    RESULT_JSON.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--groups", default="all")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    steps = 20 if args.smoke else STEPS
    all_cases = build_cases(steps=steps)
    if args.smoke:
        groups = ["base_repaint"]
        # 只挑一个样例快速检查
        all_cases = {"base_repaint": [c for c in all_cases["base_repaint"]
                                      if c["case_id"] == "image_00_center"]}
    else:
        groups = GROUP_ORDER if args.groups == "all" else args.groups.split(",")

    if args.smoke:
        # 快速检查模式的结果单独放，不污染正式实验目录
        global RESULT_DIR, RESULT_JSON
        RESULT_DIR = ROOT / "outputs" / "repaint_smoke"
        RESULT_JSON = RESULT_DIR / "results.json"

    print("Loading notebook environment ...", flush=True)
    env = load_notebook_environment()
    device = env["DEVICE"]
    print("Device:", device, "| steps:", steps, flush=True)
    schedule = env["make_schedule"](steps, device)

    results = load_results()
    results["meta"] = {
        "device": str(device),
        "gpu": torch.cuda.get_device_name(0) if device == "cuda" else None,
        "torch": torch.__version__,
        "steps": steps,
        "jump_length": DEFAULT_JUMP_LENGTH,
        "weights": str(env["WEIGHTS_PATH"]),
    }
    save_results(results)

    for group in groups:
        for case in all_cases.get(group, []):
            key = f"{case['group']}/{case['case_id']}"
            if key in results["runs"] and not args.force:
                print(f"[skip] {key}", flush=True)
                continue
            print(f"[run ] {key} ...", flush=True)
            record = run_case(case, env, schedule)
            record["key"] = key
            results["runs"][key] = record
            save_results(results)
            print(f"       done in {record['elapsed_sec']} s | calls={record['model_calls']} | "
                  f"peak={record['peak_mem_mb']} MB | vis_max={record['visible_max_abs_diff']} | "
                  f"MAE={record['missing_mae']} PSNR={record['missing_psnr']} SSIM={record['missing_ssim']}",
                  flush=True)

    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
