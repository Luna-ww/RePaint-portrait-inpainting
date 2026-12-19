# outputs 目录导览

> 本文件由 `make_index.py` 根据 `outputs/repaint/results.json` 自动生成；重新运行 `python make_index.py` 可刷新。所有路径都相对于项目根目录。

## 1. 目录结构

```text
data/
├─ raw/                               10 张 1024×1024 原始下载文件（5 FFHQ 真实 + 5 SDXL 合成），不改动
└─ processed/                         10 张外部图的 256×256 完整参考图：<name>_256.png
outputs/
├─ generated_00.png .. generated_03.png   4 张模型生成人像（256×256 完整参考图，Notebook 第 3 节输出）
├─ occlusion_examples/                28 组遮挡样例（14 张图 × center/band），命名规则见第 2 节
├─ repaint/
│   ├─ results.json                   78 次运行的全部记录（参数 + 指标 + 耗时 + 显存 + 结果图路径）
│   ├─ <group>/<case_id>.png          各组修复结果图，见第 4、5 节
│   └─ process/                       过程快照：image_00_center（seed=1000）走到各噪声档时的画布
├─ logs/                              运行日志（4 个）
├─ backup/                            修改 notebook 前的备份
└─ README.md                          本文件
docx/
├─ report.tex / report.pdf            报告
└─ figures/                           报告插图（由 make_figures.py 生成）
```

## 2. 14 张图片的编号与路径

统一编号 `id` 共 14 个。对任意 `id` 和任意遮挡 `mask`（`center` 或 `band`）：

```text
完整参考图（遮挡样例里的一份）  outputs/occlusion_examples/<id>_<mask>_reference.png
遮挡后的输入图（算法实际看到的） outputs/occlusion_examples/<id>_<mask>_observed.png
掩码（白=可见 1，黑=缺损 0）    outputs/occlusion_examples/<id>_<mask>_known_mask.png
```

例如 `image_00` + `center`：

```text
outputs/occlusion_examples/image_00_center_reference.png
outputs/occlusion_examples/image_00_center_observed.png
outputs/occlusion_examples/image_00_center_known_mask.png
```

| 编号 id | 来源 | 完整参考图（256×256，canonical 路径） |
| --- | --- | --- |
| `image_00` | 模型生成人像（Notebook 第 3 节，seed=20261205） | `outputs/generated_00.png` |
| `image_01` | 模型生成人像（Notebook 第 3 节，seed=20261206） | `outputs/generated_01.png` |
| `image_02` | 模型生成人像（Notebook 第 3 节，seed=20261207） | `outputs/generated_02.png` |
| `image_03` | 模型生成人像（Notebook 第 3 节，seed=20261208） | `outputs/generated_03.png` |
| `real_ffhq_01` | FFHQ 真实人像（原始文件 data/raw/real_ffhq_01.png） | `data/processed/real_ffhq_01_256.png` |
| `real_ffhq_02` | FFHQ 真实人像（原始文件 data/raw/real_ffhq_02.png） | `data/processed/real_ffhq_02_256.png` |
| `real_ffhq_03` | FFHQ 真实人像（原始文件 data/raw/real_ffhq_03.png） | `data/processed/real_ffhq_03_256.png` |
| `real_ffhq_04` | FFHQ 真实人像（原始文件 data/raw/real_ffhq_04.png） | `data/processed/real_ffhq_04_256.png` |
| `real_ffhq_05` | FFHQ 真实人像（原始文件 data/raw/real_ffhq_05.png） | `data/processed/real_ffhq_05_256.png` |
| `synthetic_01` | SDXL 合成人像（原始文件 data/raw/synthetic_01.jpg） | `data/processed/synthetic_01_256.png` |
| `synthetic_02` | SDXL 合成人像（原始文件 data/raw/synthetic_02.jpg） | `data/processed/synthetic_02_256.png` |
| `synthetic_03` | SDXL 合成人像（原始文件 data/raw/synthetic_03.jpg） | `data/processed/synthetic_03_256.png` |
| `synthetic_04` | SDXL 合成人像（原始文件 data/raw/synthetic_04.jpg） | `data/processed/synthetic_04_256.png` |
| `synthetic_05` | SDXL 合成人像（原始文件 data/raw/synthetic_05.jpg） | `data/processed/synthetic_05_256.png` |

说明：4 张生成人像的完整参考图 `outputs/generated_0X.png` 与 `outputs/occlusion_examples/image_0X_<mask>_reference.png` 内容相同；外部图片的 `data/processed/<name>_256.png` 与 `outputs/occlusion_examples/<name>_<mask>_reference.png` 内容相同，后者只是按样例命名多存了一份，方便直接对照。`prepare_examples.py` 可一键重建以上全部样例文件。

## 3. 六种通用遮挡模板与语义遮挡

掩码约定与 Notebook 一致：**1=可见，0=缺损**；掩码图白色为可见、黑色为缺损；observed 图的缺损处填灰色占位 127。

| 掩码名 | 说明 | 缺损像素框（行, 列，左闭右开） | 缺损像素数 | 缺失比例 |
| --- | --- | --- | ---: | ---: |
| `center` | 中央方块（Notebook 模板） | 行 72:184，列 72:184 | 12,544 | 19.14% |
| `band` | 横条，盖住双眼一带（Notebook 模板） | 行 88:144，列 32:224 | 10,752 | 16.41% |
| `small` | 中央小方块 | 行 96:160，列 96:160 | 4,096 | 6.25% |
| `large` | 中央大方块 | 行 48:208，列 48:208 | 25,600 | 39.06% |
| `side` | 偏左方框 | 行 64:176，列 24:120 | 10,752 | 16.41% |
| `eyes` | 只盖双眼的细横条 | 行 96:128，列 56:200 | 4,608 | 7.03% |

语义遮挡由 `SEMANTIC_MASK_BOXES` 按图片手工核对，三块面积都约 2048 像素（3.1%）：

| 图片 | 掩码名 | 意义 | 缺损像素框（行, 列，左闭右开） | 缺失比例 |
| --- | --- | --- | --- | ---: |
| `image_00` | `one_eye` | 画面右侧眼部区域（含眼睑周边） | 行 100:132，列 128:192 | 3.12% |
| `image_00` | `nose` | 鼻子 | 行 128:171，列 104:152 | 3.15% |
| `image_00` | `mouth` | 嘴巴与邻近口周 | 行 174:206，列 92:156 | 3.12% |
| `image_02` | `one_eye` | 画面右侧眼部区域（含眼睑周边） | 行 100:132，列 128:192 | 3.12% |
| `image_02` | `nose` | 鼻子 | 行 128:171，列 104:152 | 3.15% |
| `image_02` | `mouth` | 嘴巴与邻近口周 | 行 174:206，列 94:158 | 3.12% |

## 4. 实验组与结果图命名

修复结果统一存放在 `outputs/repaint/<group>/<case_id>.png`，`case_id` 以图片编号 `id` 开头，后面跟遮挡名及可选后缀。

| 实验组目录 | 含义 | 条件 | 运行次数 |
| --- | --- | --- | ---: |
| `outputs/repaint/base_repaint/` | 基础 RePaint（r=1，不重采样） | 4 张生成人像 × center/band，seed=1000+图片序号 | 8 |
| `outputs/repaint/baseline_paste/` | 对照：先生成再贴回 | 无条件生成一张新人脸后直接贴回可见像素，不看上下文 | 8 |
| `outputs/repaint/seeds/` | 随机种子对照（r=1） | image_00_center 与 image_02_band 各换 4 个种子 | 7 |
| `outputs/repaint/seeds_masks/` | 遮挡面积 × 多种子补充（r=1） | image_00 的 small / large 遮挡再各跑 seed=1001..1003 | 6 |
| `outputs/repaint/masks/` | 遮挡位置与面积（r=1） | image_00、image_02 的 small / large / side / eyes 遮挡 | 8 |
| `outputs/repaint/visible_noise/` | 可见区域带噪（r=1） | 可见像素加高斯噪声，σ=10/25/50（0..255 像素值单位） | 4 |
| `outputs/repaint/raw_sources/` | 图片来源变化（r=1） | 5 张 FFHQ 真实人像 + 5 张 SDXL 合成人像 × center/band | 20 |
| `outputs/repaint/resample_r2/` | 重采样 r=2 | jump_length=10，每段走 2 遍，image_00..03 × center | 4 |
| `outputs/repaint/resample_r4/` | 重采样 r=4 | jump_length=10，image_00_center 与 image_01_band | 2 |
| `outputs/repaint/resample_r10/` | 重采样 r=10 | jump_length=10，image_00_center | 1 |
| `outputs/repaint/semantic_masks/` | 语义部位精细遮挡（r=1） | image_00、image_02 各做单侧眼部、鼻子、嘴巴；手工商定，均约 3.1% | 6 |
| `outputs/repaint/resample_stability/` | 重采样稳定性补充 | image_01_band 的 r=1/r=4 各补 seed=1000、1002；与已有 seed=1001 合成三种子对照 | 4 |

命名示例：
- `outputs/repaint/base_repaint/image_00_center.png`：基础 RePaint 修复 `image_00` 的中央遮挡
- `outputs/repaint/resample_r4/image_00_center.png`：同一输入改用重采样 r=4
- `outputs/repaint/seeds/image_00_center_s1002.png`：同输入只把种子换成 1002
- `outputs/repaint/masks/image_00_large.png`：`image_00` 换成大面积遮挡
- `outputs/repaint/visible_noise/image_00_center_noise025.png`：可见区加 σ=25 的噪声
- `outputs/repaint/raw_sources/real_ffhq_03_band.png`：真实 FFHQ 照片 + 横条遮挡
- `outputs/repaint/semantic_masks/image_00_nose.png`：`image_00` 的鼻子语义遮挡
- `outputs/repaint/resample_stability/image_01_band_r4_s1000.png`：重采样 r=4、seed=1000

总计 78 次运行；`results.json` 中每个字段都有记录：参数（`method`、`mask`、`seed`、`steps`、`jump_length`、`jump_n_sample`、`noise_sigma` 等）、指标（`missing_mae` / `missing_rmse` / `missing_psnr` / `missing_ssim` 只在缺损区统计，`visible_max_abs_diff` / `visible_mean_abs_diff` / `visible_changed_ratio` 对照输入图的可见区）、开销（`elapsed_sec`、`model_calls`、`peak_mem_mb`）以及结果图路径与 SHA-256。

## 5. 全部运行明细（按实验组）

### `base_repaint` — 基础 RePaint（r=1，不重采样）（8 次）

遮挡图与掩码路径按第 2 节规则由 `<id>` 和遮挡名拼出。

| 结果图路径 | 图片 | 遮挡 | 条件 | PSNR↑ | SSIM↑ | MAE↓ | 可见区最大差 | 耗时(s) |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| `outputs/repaint/base_repaint/image_00_center.png` | `image_00` | center | RePaint r=1，seed=1000 | 21.91 | 0.7246 | 14.39 | 0 | 34.7 |
| `outputs/repaint/base_repaint/image_00_band.png` | `image_00` | band | RePaint r=1，seed=1000 | 18.64 | 0.5220 | 21.03 | 0 | 34.3 |
| `outputs/repaint/base_repaint/image_01_center.png` | `image_01` | center | RePaint r=1，seed=1001 | 17.65 | 0.7127 | 21.94 | 0 | 34.4 |
| `outputs/repaint/base_repaint/image_01_band.png` | `image_01` | band | RePaint r=1，seed=1001 | 13.92 | 0.4781 | 33.72 | 0 | 34.1 |
| `outputs/repaint/base_repaint/image_02_center.png` | `image_02` | center | RePaint r=1，seed=1002 | 21.93 | 0.7438 | 15.46 | 0 | 34.1 |
| `outputs/repaint/base_repaint/image_02_band.png` | `image_02` | band | RePaint r=1，seed=1002 | 23.91 | 0.6849 | 10.91 | 0 | 34.1 |
| `outputs/repaint/base_repaint/image_03_center.png` | `image_03` | center | RePaint r=1，seed=1003 | 19.82 | 0.6427 | 16.29 | 0 | 33.1 |
| `outputs/repaint/base_repaint/image_03_band.png` | `image_03` | band | RePaint r=1，seed=1003 | 17.80 | 0.5255 | 20.92 | 0 | 33.8 |

### `baseline_paste` — 对照：先生成再贴回（8 次）

遮挡图与掩码路径按第 2 节规则由 `<id>` 和遮挡名拼出。

| 结果图路径 | 图片 | 遮挡 | 条件 | PSNR↑ | SSIM↑ | MAE↓ | 可见区最大差 | 耗时(s) |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| `outputs/repaint/baseline_paste/image_00_center.png` | `image_00` | center | 先生成再贴回，seed=20270000 | 9.72 | 0.3932 | 77.69 | 0 | 32.3 |
| `outputs/repaint/baseline_paste/image_00_band.png` | `image_00` | band | 先生成再贴回，seed=20270001 | 6.66 | 0.3106 | 105.75 | 0 | 32.2 |
| `outputs/repaint/baseline_paste/image_01_center.png` | `image_01` | center | 先生成再贴回，seed=20270002 | 4.84 | 0.3323 | 137.10 | 0 | 32.3 |
| `outputs/repaint/baseline_paste/image_01_band.png` | `image_01` | band | 先生成再贴回，seed=20270003 | 8.88 | 0.3389 | 79.12 | 0 | 32.6 |
| `outputs/repaint/baseline_paste/image_02_center.png` | `image_02` | center | 先生成再贴回，seed=20270004 | 7.15 | 0.2775 | 101.13 | 0 | 34.6 |
| `outputs/repaint/baseline_paste/image_02_band.png` | `image_02` | band | 先生成再贴回，seed=20270005 | 7.88 | 0.2403 | 88.15 | 0 | 32.7 |
| `outputs/repaint/baseline_paste/image_03_center.png` | `image_03` | center | 先生成再贴回，seed=20270006 | 11.38 | 0.3615 | 56.15 | 0 | 32.2 |
| `outputs/repaint/baseline_paste/image_03_band.png` | `image_03` | band | 先生成再贴回，seed=20270007 | 10.35 | 0.2866 | 57.45 | 0 | 34.1 |

### `seeds` — 随机种子对照（r=1）（7 次）

遮挡图与掩码路径按第 2 节规则由 `<id>` 和遮挡名拼出。

| 结果图路径 | 图片 | 遮挡 | 条件 | PSNR↑ | SSIM↑ | MAE↓ | 可见区最大差 | 耗时(s) |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| `outputs/repaint/seeds/image_00_center_s1000.png` | `image_00` | center | RePaint r=1，seed=1000 | 21.91 | 0.7246 | 14.39 | 0 | 44.6 |
| `outputs/repaint/seeds/image_00_center_s1001.png` | `image_00` | center | RePaint r=1，seed=1001 | 19.00 | 0.6227 | 16.70 | 0 | 44.5 |
| `outputs/repaint/seeds/image_00_center_s1002.png` | `image_00` | center | RePaint r=1，seed=1002 | 19.84 | 0.6700 | 17.31 | 0 | 34.1 |
| `outputs/repaint/seeds/image_00_center_s1003.png` | `image_00` | center | RePaint r=1，seed=1003 | 21.93 | 0.6452 | 13.82 | 0 | 34.3 |
| `outputs/repaint/seeds/image_02_band_s1000.png` | `image_02` | band | RePaint r=1，seed=1000 | 20.80 | 0.5713 | 16.80 | 0 | 34.0 |
| `outputs/repaint/seeds/image_02_band_s1001.png` | `image_02` | band | RePaint r=1，seed=1001 | 20.39 | 0.5647 | 16.01 | 0 | 33.6 |
| `outputs/repaint/seeds/image_02_band_s1003.png` | `image_02` | band | RePaint r=1，seed=1003 | 18.15 | 0.5142 | 20.47 | 0 | 34.6 |

### `seeds_masks` — 遮挡面积 × 多种子补充（r=1）（6 次）

遮挡图与掩码路径按第 2 节规则由 `<id>` 和遮挡名拼出。

| 结果图路径 | 图片 | 遮挡 | 条件 | PSNR↑ | SSIM↑ | MAE↓ | 可见区最大差 | 耗时(s) |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| `outputs/repaint/seeds_masks/image_00_small_s1001.png` | `image_00` | small | RePaint r=1，seed=1001 | 21.98 | 0.6372 | 13.61 | 0 | 34.0 |
| `outputs/repaint/seeds_masks/image_00_small_s1002.png` | `image_00` | small | RePaint r=1，seed=1002 | 22.89 | 0.7144 | 12.40 | 0 | 33.8 |
| `outputs/repaint/seeds_masks/image_00_small_s1003.png` | `image_00` | small | RePaint r=1，seed=1003 | 23.25 | 0.6817 | 12.75 | 0 | 33.6 |
| `outputs/repaint/seeds_masks/image_00_large_s1001.png` | `image_00` | large | RePaint r=1，seed=1001 | 14.19 | 0.3898 | 38.80 | 0 | 34.2 |
| `outputs/repaint/seeds_masks/image_00_large_s1002.png` | `image_00` | large | RePaint r=1，seed=1002 | 15.16 | 0.4605 | 35.92 | 0 | 34.1 |
| `outputs/repaint/seeds_masks/image_00_large_s1003.png` | `image_00` | large | RePaint r=1，seed=1003 | 17.41 | 0.5184 | 24.06 | 0 | 33.7 |

### `masks` — 遮挡位置与面积（r=1）（8 次）

遮挡图与掩码路径按第 2 节规则由 `<id>` 和遮挡名拼出。

| 结果图路径 | 图片 | 遮挡 | 条件 | PSNR↑ | SSIM↑ | MAE↓ | 可见区最大差 | 耗时(s) |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| `outputs/repaint/masks/image_00_small.png` | `image_00` | small | RePaint r=1，seed=1000 | 24.08 | 0.7222 | 11.35 | 0 | 34.2 |
| `outputs/repaint/masks/image_00_large.png` | `image_00` | large | RePaint r=1，seed=1000 | 18.54 | 0.5430 | 20.92 | 0 | 34.1 |
| `outputs/repaint/masks/image_00_side.png` | `image_00` | side | RePaint r=1，seed=1000 | 17.93 | 0.5457 | 20.80 | 0 | 34.1 |
| `outputs/repaint/masks/image_00_eyes.png` | `image_00` | eyes | RePaint r=1，seed=1000 | 21.14 | 0.5831 | 15.91 | 0 | 34.3 |
| `outputs/repaint/masks/image_02_small.png` | `image_02` | small | RePaint r=1，seed=1002 | 23.27 | 0.7759 | 13.56 | 0 | 34.6 |
| `outputs/repaint/masks/image_02_large.png` | `image_02` | large | RePaint r=1，seed=1002 | 19.08 | 0.5955 | 20.01 | 0 | 34.0 |
| `outputs/repaint/masks/image_02_side.png` | `image_02` | side | RePaint r=1，seed=1002 | 20.50 | 0.6187 | 16.69 | 0 | 34.3 |
| `outputs/repaint/masks/image_02_eyes.png` | `image_02` | eyes | RePaint r=1，seed=1002 | 23.66 | 0.7203 | 10.89 | 0 | 33.9 |

### `visible_noise` — 可见区域带噪（r=1）（4 次）

遮挡图与掩码路径按第 2 节规则由 `<id>` 和遮挡名拼出。

| 结果图路径 | 图片 | 遮挡 | 条件 | PSNR↑ | SSIM↑ | MAE↓ | 可见区最大差 | 耗时(s) |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| `outputs/repaint/visible_noise/image_00_center_noise010.png` | `image_00` | center | RePaint r=1，seed=1000，可见区噪声 σ=10 | 21.79 | 0.6427 | 14.93 | 0 | 33.8 |
| `outputs/repaint/visible_noise/image_00_center_noise025.png` | `image_00` | center | RePaint r=1，seed=1000，可见区噪声 σ=25 | 21.13 | 0.4545 | 16.85 | 0 | 33.7 |
| `outputs/repaint/visible_noise/image_00_center_noise050.png` | `image_00` | center | RePaint r=1，seed=1000，可见区噪声 σ=50 | 19.55 | 0.2845 | 21.22 | 0 | 33.6 |
| `outputs/repaint/visible_noise/image_02_band_noise025.png` | `image_02` | band | RePaint r=1，seed=1002，可见区噪声 σ=25 | 23.11 | 0.4373 | 13.02 | 0 | 33.6 |

### `raw_sources` — 图片来源变化（r=1）（20 次）

遮挡图与掩码路径按第 2 节规则由 `<id>` 和遮挡名拼出。

| 结果图路径 | 图片 | 遮挡 | 条件 | PSNR↑ | SSIM↑ | MAE↓ | 可见区最大差 | 耗时(s) |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| `outputs/repaint/raw_sources/real_ffhq_01_center.png` | `real_ffhq_01` | center | RePaint r=1，seed=1000 | 20.58 | 0.4944 | 18.51 | 0 | 34.7 |
| `outputs/repaint/raw_sources/real_ffhq_02_center.png` | `real_ffhq_02` | center | RePaint r=1，seed=1001 | 16.60 | 0.5396 | 28.99 | 0 | 34.2 |
| `outputs/repaint/raw_sources/real_ffhq_03_center.png` | `real_ffhq_03` | center | RePaint r=1，seed=1002 | 24.52 | 0.6345 | 10.37 | 0 | 33.6 |
| `outputs/repaint/raw_sources/real_ffhq_04_center.png` | `real_ffhq_04` | center | RePaint r=1，seed=1003 | 13.39 | 0.4766 | 40.43 | 0 | 33.9 |
| `outputs/repaint/raw_sources/real_ffhq_05_center.png` | `real_ffhq_05` | center | RePaint r=1，seed=1004 | 16.09 | 0.4314 | 31.60 | 0 | 33.9 |
| `outputs/repaint/raw_sources/real_ffhq_01_band.png` | `real_ffhq_01` | band | RePaint r=1，seed=1000 | 11.45 | 0.3369 | 44.52 | 0 | 33.8 |
| `outputs/repaint/raw_sources/real_ffhq_03_band.png` | `real_ffhq_03` | band | RePaint r=1，seed=1002 | 17.73 | 0.4151 | 23.51 | 0 | 33.7 |
| `outputs/repaint/raw_sources/real_ffhq_05_band.png` | `real_ffhq_05` | band | RePaint r=1，seed=1004 | 17.84 | 0.3704 | 23.56 | 0 | 33.6 |
| `outputs/repaint/raw_sources/synthetic_01_center.png` | `synthetic_01` | center | RePaint r=1，seed=1000 | 13.04 | 0.2241 | 44.50 | 0 | 34.0 |
| `outputs/repaint/raw_sources/synthetic_02_center.png` | `synthetic_02` | center | RePaint r=1，seed=1001 | 11.00 | 0.2080 | 56.62 | 0 | 33.8 |
| `outputs/repaint/raw_sources/synthetic_03_center.png` | `synthetic_03` | center | RePaint r=1，seed=1002 | 13.37 | 0.2739 | 42.80 | 0 | 33.6 |
| `outputs/repaint/raw_sources/synthetic_04_center.png` | `synthetic_04` | center | RePaint r=1，seed=1003 | 12.72 | 0.3571 | 43.09 | 0 | 33.5 |
| `outputs/repaint/raw_sources/synthetic_05_center.png` | `synthetic_05` | center | RePaint r=1，seed=1004 | 10.23 | 0.2153 | 60.02 | 0 | 34.0 |
| `outputs/repaint/raw_sources/synthetic_01_band.png` | `synthetic_01` | band | RePaint r=1，seed=1000 | 11.27 | 0.2982 | 52.74 | 0 | 34.0 |
| `outputs/repaint/raw_sources/synthetic_03_band.png` | `synthetic_03` | band | RePaint r=1，seed=1002 | 11.34 | 0.2303 | 51.18 | 0 | 34.0 |
| `outputs/repaint/raw_sources/real_ffhq_02_band.png` | `real_ffhq_02` | band | RePaint r=1，seed=1001 | 12.73 | 0.4133 | 39.92 | 0 | 34.7 |
| `outputs/repaint/raw_sources/real_ffhq_04_band.png` | `real_ffhq_04` | band | RePaint r=1，seed=1003 | 15.25 | 0.4159 | 31.73 | 0 | 33.7 |
| `outputs/repaint/raw_sources/synthetic_02_band.png` | `synthetic_02` | band | RePaint r=1，seed=1001 | 11.78 | 0.2041 | 48.26 | 0 | 33.8 |
| `outputs/repaint/raw_sources/synthetic_04_band.png` | `synthetic_04` | band | RePaint r=1，seed=1003 | 13.59 | 0.3147 | 38.94 | 0 | 33.7 |
| `outputs/repaint/raw_sources/synthetic_05_band.png` | `synthetic_05` | band | RePaint r=1，seed=1004 | 13.98 | 0.3663 | 36.59 | 0 | 33.9 |

### `resample_r2` — 重采样 r=2（4 次）

遮挡图与掩码路径按第 2 节规则由 `<id>` 和遮挡名拼出。

| 结果图路径 | 图片 | 遮挡 | 条件 | PSNR↑ | SSIM↑ | MAE↓ | 可见区最大差 | 耗时(s) |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| `outputs/repaint/resample_r2/image_00_center.png` | `image_00` | center | RePaint r=2（jump_length=10），seed=1000 | 20.25 | 0.6835 | 13.94 | 0 | 67.0 |
| `outputs/repaint/resample_r2/image_01_center.png` | `image_01` | center | RePaint r=2（jump_length=10），seed=1001 | 19.22 | 0.7637 | 14.51 | 0 | 67.8 |
| `outputs/repaint/resample_r2/image_02_center.png` | `image_02` | center | RePaint r=2（jump_length=10），seed=1002 | 17.51 | 0.5627 | 23.93 | 0 | 66.1 |
| `outputs/repaint/resample_r2/image_03_center.png` | `image_03` | center | RePaint r=2（jump_length=10），seed=1003 | 22.60 | 0.7400 | 12.53 | 0 | 65.8 |

### `resample_r4` — 重采样 r=4（2 次）

遮挡图与掩码路径按第 2 节规则由 `<id>` 和遮挡名拼出。

| 结果图路径 | 图片 | 遮挡 | 条件 | PSNR↑ | SSIM↑ | MAE↓ | 可见区最大差 | 耗时(s) |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| `outputs/repaint/resample_r4/image_00_center.png` | `image_00` | center | RePaint r=4（jump_length=10），seed=1000 | 18.90 | 0.6671 | 15.69 | 0 | 132.6 |
| `outputs/repaint/resample_r4/image_01_band.png` | `image_01` | band | RePaint r=4（jump_length=10），seed=1001 | 18.66 | 0.5772 | 17.99 | 0 | 134.8 |

### `resample_r10` — 重采样 r=10（1 次）

遮挡图与掩码路径按第 2 节规则由 `<id>` 和遮挡名拼出。

| 结果图路径 | 图片 | 遮挡 | 条件 | PSNR↑ | SSIM↑ | MAE↓ | 可见区最大差 | 耗时(s) |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| `outputs/repaint/resample_r10/image_00_center.png` | `image_00` | center | RePaint r=10（jump_length=10），seed=1000 | 21.63 | 0.6511 | 13.09 | 0 | 336.1 |

### `semantic_masks` — 语义部位精细遮挡（r=1）（6 次）

遮挡图与掩码路径按第 2 节规则由 `<id>` 和遮挡名拼出。

| 结果图路径 | 图片 | 遮挡 | 条件 | PSNR↑ | SSIM↑ | MAE↓ | 可见区最大差 | 耗时(s) |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| `outputs/repaint/semantic_masks/image_00_one_eye.png` | `image_00` | one_eye | RePaint r=1，seed=1000 | 21.50 | 0.5870 | 14.82 | 0 | 34.4 |
| `outputs/repaint/semantic_masks/image_00_nose.png` | `image_00` | nose | RePaint r=1，seed=1000 | 28.09 | 0.7379 | 7.69 | 0 | 34.5 |
| `outputs/repaint/semantic_masks/image_00_mouth.png` | `image_00` | mouth | RePaint r=1，seed=1000 | 16.08 | 0.2754 | 28.95 | 0 | 34.5 |
| `outputs/repaint/semantic_masks/image_02_one_eye.png` | `image_02` | one_eye | RePaint r=1，seed=1002 | 21.26 | 0.6747 | 13.46 | 0 | 33.7 |
| `outputs/repaint/semantic_masks/image_02_nose.png` | `image_02` | nose | RePaint r=1，seed=1002 | 21.74 | 0.7154 | 14.41 | 0 | 34.2 |
| `outputs/repaint/semantic_masks/image_02_mouth.png` | `image_02` | mouth | RePaint r=1，seed=1002 | 22.43 | 0.6414 | 13.40 | 0 | 34.1 |

### `resample_stability` — 重采样稳定性补充（4 次）

遮挡图与掩码路径按第 2 节规则由 `<id>` 和遮挡名拼出。

| 结果图路径 | 图片 | 遮挡 | 条件 | PSNR↑ | SSIM↑ | MAE↓ | 可见区最大差 | 耗时(s) |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| `outputs/repaint/resample_stability/image_01_band_r1_s1000.png` | `image_01` | band | RePaint r=1，seed=1000 | 16.70 | 0.5436 | 25.72 | 0 | 33.9 |
| `outputs/repaint/resample_stability/image_01_band_r1_s1002.png` | `image_01` | band | RePaint r=1，seed=1002 | 16.01 | 0.5044 | 26.19 | 0 | 33.9 |
| `outputs/repaint/resample_stability/image_01_band_r4_s1000.png` | `image_01` | band | RePaint r=4（jump_length=10），seed=1000 | 16.96 | 0.6521 | 20.44 | 0 | 135.3 |
| `outputs/repaint/resample_stability/image_01_band_r4_s1002.png` | `image_01` | band | RePaint r=4（jump_length=10），seed=1002 | 19.25 | 0.6513 | 16.16 | 0 | 136.0 |

## 6. 其它文件

- `outputs/repaint/process/step_249.png … step_000.png, final.png`：`image_00_center`、seed=1000 在采样途中各个档位截下的画布（`meta.json` 说明档位含义）。
- `outputs/logs/`：正式批量与过程快照的运行日志；本次补充的语义遮挡、重采样稳定性也写入同一 `results.json`。
- `outputs/backup/portrait-inpainting.ipynb`：写入第 5 节之前的工作 notebook 备份。
- `docx/figures/`：报告插图（`fig_route.png`、`fig_process.png`、`fig_compare.png`、`fig_main_all.png`、`fig_masks.png`、`fig_seeds.png`、`fig_resample.png`、`fig_real_ffhq.png`、`fig_synthetic.png`、`fig_noise.png`，以及新增的配对误差图、误差热图、来源分布图、语义遮挡图与重采样稳定性图）。

