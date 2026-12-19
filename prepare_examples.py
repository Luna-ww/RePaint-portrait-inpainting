"""准备全部 14 张参考图的 256×256 样例文件（路径统一，方便查找）：

1. data/processed/<name>_256.png
   10 张外部人像（5 张 FFHQ 真实照片 + 5 张 SDXL 合成人像）经预处理后的 256×256 完整参考图；
   不覆盖 data/raw 里的 1024×1024 原始文件。
   （4 张模型生成人像的完整参考图本来就是 256×256，位于 outputs/generated_00..03.png。）

2. outputs/occlusion_examples/<id>_<mask>_reference.png / _observed.png / _known_mask.png
   14 张图 × 两种模板遮挡（center / band）= 28 组，每组 3 个文件：
   - _reference.png   256×256 完整参考图（与完整图内容相同，放在这里方便并排查看）
   - _observed.png    修复算法的输入：可见像素来自参考图，缺损处填灰色占位 127
   - _known_mask.png  掩码：白色=可见(1)，黑色=缺损(0)，与 Notebook 第 4 节约定一致

   统一编号（id）：
   - image_00 .. image_03   模型生成人像（= outputs/generated_00..03.png；Notebook 第 4 节生成）
   - real_ffhq_01 .. _05    FFHQ 真实人像（= data/raw/real_ffhq_0X.png）
   - synthetic_01 .. _05    SDXL 合成人像（= data/raw/synthetic_0X.jpg）

该脚本可重复运行，结果与 Notebook 第 4 节对生成人像的输出完全一致。
"""

from pathlib import Path

import numpy as np
from PIL import Image

import run_experiments as rx

ROOT = rx.ROOT
PROCESSED_DIR = ROOT / "data" / "processed"
EXAMPLE_DIR = ROOT / "outputs" / "occlusion_examples"

GEN_IDS = [f"image_{i:02d}" for i in range(4)]
EXTERNAL_NAMES = [f"real_ffhq_{i:02d}" for i in range(1, 6)] + [f"synthetic_{i:02d}" for i in range(1, 6)]


def save_examples(image_id, reference):
    """为一张 256×256 参考图保存 center / band 两种遮挡的 3 件套文件。"""
    assert reference.shape == (256, 256, 3) and reference.dtype == np.uint8
    for mask_name in ["center", "band"]:
        known_mask = rx.make_known_mask(mask_name)
        observed = rx.make_observed(reference, known_mask)
        example_id = f"{image_id}_{mask_name}"
        Image.fromarray(reference).save(EXAMPLE_DIR / f"{example_id}_reference.png")
        Image.fromarray(observed).save(EXAMPLE_DIR / f"{example_id}_observed.png")
        Image.fromarray((known_mask * 255).astype(np.uint8)).save(
            EXAMPLE_DIR / f"{example_id}_known_mask.png")


def main():
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    EXAMPLE_DIR.mkdir(parents=True, exist_ok=True)

    # 4 张模型生成人像：完整参考图已在 outputs/generated_00..03.png
    for image_id in GEN_IDS:
        reference = rx.load_gen_reference(image_id)
        save_examples(image_id, reference)

    # 10 张外部人像：保存 256×256 参考图 + 两种遮挡样例
    for name in EXTERNAL_NAMES:
        reference = rx.load_raw_reference(name)
        Image.fromarray(reference).save(PROCESSED_DIR / f"{name}_256.png")
        save_examples(name, reference)

    total_sets = len(GEN_IDS) + len(EXTERNAL_NAMES)
    print(f"processed references saved: {len(EXTERNAL_NAMES)} -> {PROCESSED_DIR.relative_to(ROOT)}")
    print(f"occlusion examples saved: {total_sets} sets x 2 masks x 3 files -> {EXAMPLE_DIR.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
