# data/raw：初始人像实验样例（5 张真实 + 5 张合成）

本目录提供 10 张 `1024×1024` 单人肖像，作为后续缩放、裁剪、色彩转换、检测或重建流程的初始实验样例：

- **5 张真实公开人像**：来自 NVIDIA 的 Flickr-Faces-HQ（FFHQ）官方数据集，选用自然户外、展位或室内活动背景，避免纯色摄影棚风格。
- **5 张合成人像**：由原目录的 10 张写实 AI 合成肖像减半保留，仅作为流程联调与真实/合成对比样本。

> **不要把两类图片混为同一来源**：`real_ffhq_*.png` 是真实人物照片的 FFHQ 对齐裁剪版本；`synthetic_*.jpg` 是 AI 生成的虚构人物，不对应真实个人。

## 目录内容

```text
data/raw/
├── real_ffhq_01.png ... real_ffhq_05.png   # 5 张 FFHQ 真实人像
├── synthetic_01.jpg ... synthetic_05.jpg   # 5 张写实 AI 合成人像
├── ffhq_selected_metadata.json             # 5 张 FFHQ 图片的官方元数据快照
├── LICENSE-FFHQ.txt                        # FFHQ 官方许可说明
├── LICENSE-CC-BY-4.0.txt                   # 合成人像数据集的 CC BY 4.0 许可原文
└── README.md
```

---

## 一、真实公开人像：FFHQ（5 张）

### 1. 官方来源与适用范围

- **数据集**：Flickr-Faces-HQ Dataset（FFHQ），NVIDIA
- **官方 GitHub 仓库**：<https://github.com/NVlabs/ffhq-dataset>
- **固定版本（commit）**：<https://github.com/NVlabs/ffhq-dataset/tree/4826aa6ea77aa7f1a7802b938ed7c40afb985cda>
- **官方论文**：Tero Karras, Samuli Laine, Timo Aila. *A Style-Based Generator Architecture for Generative Adversarial Networks*. CVPR 2019. <https://arxiv.org/abs/1812.04948>
- **逐图元数据**：官方 `ffhq-dataset-v2.json`（Google Drive 文件 ID：`16N0RV4fHI6joBuKbQAoG34V_cQk7vxSA`，267,793,842 字节，获取日期 2026-12-19）
- **图片下载入口**：官方 README 的 `images1024x1024` Google Drive 目录；本目录的 5 张均通过元数据中的 `image.file_url` 下载，并用 `image.file_md5` 与 `image.file_size` 校验通过。
- **数据集官方说明**：FFHQ 图片来自 Flickr，由原作者分别以 CC BY 2.0、CC BY-NC 2.0、Public Domain Mark 1.0、CC0 1.0 或 U.S. Government Work 发布；JSON 元数据、下载脚本和文档本身采用 CC BY-NC-SA 4.0。许可原文见 [`LICENSE-FFHQ.txt`](./LICENSE-FFHQ.txt)。

**使用限制（务必保留）：**

1. 仅用于**非商业研究、教学和课程实验**，不得用于商业用途。
2. FFHQ 官方明确说明：该数据集**不得用于开发或改进人脸识别技术**。如果课程实验涉及人脸识别模型训练或性能改进，不应直接使用这些 FFHQ 图片。
3. 以下 5 张均避开了 `Attribution-NonCommercial License` 图片，只选择允许为非商业目的使用、再分发和改编的逐图许可；仍应保留作者署名与许可信息。
4. 本目录未采用 CelebAMask-HQ：其官方 Dataset Agreement 明确说明仅限非商业研究，并禁止进一步复制、发布或分发数据集。

### 2. 逐图出处、作者署名与许可

| 本地文件 | FFHQ 索引 / 上游路径 | 原作者 — 作品名 | 逐图许可 | Flickr 原图页 |
| --- | --- | --- | --- | --- |
| `real_ffhq_01.png` | `#52069`<br>`images1024x1024/52000/52069.png` | **Peace Corps** — “IMG_1536” | [United States Government Work](http://www.usa.gov/copyright.shtml) | <https://www.flickr.com/photos/peacecorps/5924494999/> |
| `real_ffhq_02.png` | `#40860`<br>`images1024x1024/40000/40860.png` | **Lộc Phạm** — “DSC_4790” | [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/) | <https://www.flickr.com/photos/duyloc/38808803411/> |
| `real_ffhq_03.png` | `#43941`<br>`images1024x1024/43000/43941.png` | **Carolyn Ramsay** — “Jeffrey Hartsough, Sherman Oaks Resident” | [Public Domain Mark 1.0](https://creativecommons.org/publicdomain/mark/1.0/) | <https://www.flickr.com/photos/131514708@N02/16833637438/> |
| `real_ffhq_04.png` | `#19936`<br>`images1024x1024/19000/19936.png` | **Ethan Wells** — “IMG_0403” | [Public Domain Mark 1.0](https://creativecommons.org/publicdomain/mark/1.0/) | <https://www.flickr.com/photos/140017805@N02/41324494354/> |
| `real_ffhq_05.png` | `#14345`<br>`images1024x1024/14000/14345.png` | **Kristen Donnelly** — “DSC_7790” | [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) | <https://www.flickr.com/photos/donnelkr/5214632416/> |

逐图元数据（作者、Flickr 链接、许可 URL、上传日期、FFHQ 文件路径、MD5 等）保存在 [`ffhq_selected_metadata.json`](./ffhq_selected_metadata.json)，内容直接摘自官方 `ffhq-dataset-v2.json`，仅省略了体积较大的 68 点人脸关键点坐标。

### 3. 选图说明

从上表中 4 类可再分发许可共 40,842 张 FFHQ 图片里分层随机抽取 20 张候选，再人工查看并选出 5 张：

- 均为**成年人单人肖像**，无多人合照、墨镜或遮挡面部的物品。
- 人脸居中或接近居中，正面或轻微侧向，五官清楚，画面比例与常见头像数据接近。
- 优先保留有真实环境信息的照片：展位/图案背景、活动背景板、户外虚化街景、绿色植物与室内环境，避免纯色棚拍背景和过度磨皮的商业成片感。
- 5 张均来自 FFHQ `training` 划分；为避免重复人物，未选用同一原始照片的多重裁剪版本。

### 4. 许可状态核验边界

逐图许可与作者信息取自官方 FFHQ 元数据文件（其中 `date_crawled` 为 `2018-10-10`）。本次未能通过自动抓取复核每个 Flickr 页面当前的许可状态；若要把图片用于论文投稿、公开展示或对外再分发，建议先人工打开上表 Flickr 原图页，确认作者未删除照片或更改许可。

### 5. 必须保留的署名与引用

**数据集引用：**

```bibtex
@inproceedings{karras2019style,
  title={A Style-Based Generator Architecture for Generative Adversarial Networks},
  author={Karras, Tero and Laine, Samuli and Aila, Timo},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  year={2019}
}
```

**逐图署名（可直接放入实验记录或报告附录）：**

```text
FFHQ / Flickr-Faces-HQ Dataset, NVIDIA, arXiv:1812.04948.
Images are aligned and cropped 1024x1024 versions produced by the FFHQ authors;
local copies were renamed only and have not been further modified.

- real_ffhq_01.png: "IMG_1536" by Peace Corps (U.S. Government Work), FFHQ #52069,
  https://www.flickr.com/photos/peacecorps/5924494999/
- real_ffhq_02.png: "DSC_4790" by Lộc Phạm (CC0 1.0), FFHQ #40860,
  https://www.flickr.com/photos/duyloc/38808803411/
- real_ffhq_03.png: "Jeffrey Hartsough, Sherman Oaks Resident" by Carolyn Ramsay
  (Public Domain Mark 1.0), FFHQ #43941,
  https://www.flickr.com/photos/131514708@N02/16833637438/
- real_ffhq_04.png: "IMG_0403" by Ethan Wells (Public Domain Mark 1.0), FFHQ #19936,
  https://www.flickr.com/photos/140017805@N02/41324494354/
- real_ffhq_05.png: "DSC_7790" by Kristen Donnelly (CC BY 2.0), FFHQ #14345,
  https://www.flickr.com/photos/donnelkr/5214632416/
  License: https://creativecommons.org/licenses/by/2.0/
  Changes relative to the Flickr original: aligned and cropped by FFHQ; renamed locally.
```

---

## 二、合成人像：Stable Diffusion Face Dataset（5 张）

原 10 张 `portrait_01.jpg` 至 `portrait_10.jpg` 已减半为 5 张，并改为 `synthetic_*.jpg` 以便与真人照片区分。删除的是原 `portrait_03`、`portrait_04`、`portrait_06`、`portrait_09`、`portrait_10`，保留的图片内容未改动。

- **作者 / 发布者**：`tobecwb`（GitHub）
- **仓库**：<https://github.com/tobecwb/stable-diffusion-face-dataset>
- **固定版本（commit）**：<https://github.com/tobecwb/stable-diffusion-face-dataset/tree/df70286b946ef80356fcc807dccbac1f59d1bc8f>
- **许可**：CC BY 4.0；原文见 [`LICENSE-CC-BY-4.0.txt`](./LICENSE-CC-BY-4.0.txt)
- **性质**：作者说明 `1024×1024` 图片由 Stable Diffusion XL 1.0 生成并经过筛选与后期修复，**不是真实人物照片**。

| 本地文件 | 上一版名称 | 上游路径 | 固定版本源文件 |
| --- | --- | --- | --- |
| `synthetic_01.jpg` | `portrait_01.jpg` | `1024/man/men_0002.jpg` | [查看原图](https://github.com/tobecwb/stable-diffusion-face-dataset/blob/df70286b946ef80356fcc807dccbac1f59d1bc8f/1024/man/men_0002.jpg) |
| `synthetic_02.jpg` | `portrait_02.jpg` | `1024/man/men_0005.jpg` | [查看原图](https://github.com/tobecwb/stable-diffusion-face-dataset/blob/df70286b946ef80356fcc807dccbac1f59d1bc8f/1024/man/men_0005.jpg) |
| `synthetic_03.jpg` | `portrait_05.jpg` | `1024/woman/woman_0003.jpg` | [查看原图](https://github.com/tobecwb/stable-diffusion-face-dataset/blob/df70286b946ef80356fcc807dccbac1f59d1bc8f/1024/woman/woman_0003.jpg) |
| `synthetic_04.jpg` | `portrait_07.jpg` | `1024/woman/woman_0007.jpg` | [查看原图](https://github.com/tobecwb/stable-diffusion-face-dataset/blob/df70286b946ef80356fcc807dccbac1f59d1bc8f/1024/woman/woman_0007.jpg) |
| `synthetic_05.jpg` | `portrait_08.jpg` | `1024/woman/woman_0009.jpg` | [查看原图](https://github.com/tobecwb/stable-diffusion-face-dataset/blob/df70286b946ef80356fcc807dccbac1f59d1bc8f/1024/woman/woman_0009.jpg) |

**合成人像署名：**

```text
Portrait images from "Stable Diffusion Face Dataset" by tobecwb
Source: https://github.com/tobecwb/stable-diffusion-face-dataset
Commit: df70286b946ef80356fcc807dccbac1f59d1bc8f
License: CC BY 4.0, https://creativecommons.org/licenses/by/4.0/
Changes: Renamed only; image content was not modified.
```

---

## 三、预处理记录与格式校验

### 1. 处理记录

| 项目 | 真实人像（FFHQ） | 合成人像 |
| --- | --- | --- |
| 上游下载格式 | PNG，`1024×1024`，RGB | JPEG，`1024×1024`，RGB |
| 上游已有处理 | FFHQ 使用 dlib 自动对齐并裁剪为 `1024×1024` | 作者筛选并由 SDXL 1.0 生成，部分经后期修复 |
| 本地处理 | **仅重命名**；未缩放、裁剪、旋转、调色或重编码 | **仅重命名**；未缩放、裁剪、旋转、调色或重编码 |
| 色彩/方向处理 | 原文件已是 RGB 且无 EXIF 旋转，无需转换 | 原文件已是 RGB 且无 EXIF 旋转，无需转换 |
| 完整性核验 | MD5 与文件大小均与 FFHQ 官方元数据一致 | 已重新计算 MD5 与 SHA-256 |

### 2. 全目录格式检查

| 检查项 | 结果 |
| --- | --- |
| 总数量 | 10 张：5 张真实 PNG + 5 张合成 JPEG |
| 分辨率 | 全部为 `1024×1024` |
| 色彩模式 | 全部为 RGB，3 通道，每通道 8 位 |
| 透明通道 | 无 |
| 帧数 | 均为单帧 |
| EXIF 旋转 | 均无 `Orientation` 字段，无需旋转 |
| 嵌入 ICC | 无 |
| 真实人像逐图许可分布 | CC BY 2.0 × 1、CC0 1.0 × 1、Public Domain Mark 1.0 × 2、U.S. Government Work × 1 |
| 合成人像许可 | CC BY 4.0 × 5 |
| 含 `Attribution-NonCommercial License` 图片 | 0 张 |

### 3. 文件大小与哈希

| 本地文件 | 字节数 | MD5 | SHA-256 |
| --- | ---: | --- | --- |
| `real_ffhq_01.png` | 1233974 | `40e0eef34ea1bb70e39dd8dfe6fcfdf1` | `803dd8e181fbf735b82b907165dcc9658fa2618bc26b6e80289d481ef550f710` |
| `real_ffhq_02.png` | 1306742 | `325674b694e6426bfbb1b65b5fe7f359` | `bc5b39de8fdf32e23e91d5dcc5da649809eced8f6b420b992c14b5b54167e7ad` |
| `real_ffhq_03.png` | 1372162 | `3f4d18d47e6add286ad78452b325d5f2` | `47b940e7c467c5e0cb56229a425d96ac6b7e08cc8a6cc238e79bca576afb3b2e` |
| `real_ffhq_04.png` | 1195084 | `ed9de93a6ee86d6c333a5089d5ae6f0b` | `1ed76bd09b0cb7ea0ac05a8fdad95474a7f7cca6ca18461a04b3c065f8f3132c` |
| `real_ffhq_05.png` | 1574599 | `3ce3078e9b390af5e788bd572dca6d58` | `6cbf5ecb5e05db183148396f41c5822c0354cf09a21bbd3599b5aa282b6f3860` |
| `synthetic_01.jpg` | 533270 | `e5d178f88390c68ed7feb86d02b58934` | `d5716797880ce387a3d2fb441593a25b4e210165d37497dd362fc1bab34abdbb` |
| `synthetic_02.jpg` | 706683 | `b735da97d6be9eb10bb3c490a4b5cca2` | `080c77535b6a8bc75f9384cbe3f0fce2652062d406d789678cc3c4eaa9adf2a1` |
| `synthetic_03.jpg` | 581581 | `53987b089f205e34a9dcd6b71dda42c2` | `80acb1eae1c1b1c4a7e7841fb55c11c1987ec62421a8c7aed2b50e8ce39889c6` |
| `synthetic_04.jpg` | 561647 | `87eb53b0d0b04f3a870e727d564b4408` | `5a216d939c2b97342fa329df09847060b9a79f9e6611a78a5b545f5076abb127` |
| `synthetic_05.jpg` | 623893 | `55f84c698336dc99668c52feae0e7689` | `c9b9a0ab857e2290142b093f6735df2ec7cef351a311ccd1ddaea991f5595bdd` |

合计 10 张，共 9,689,635 字节。后续如需要 `256×256` 或 `512×512` 版本，建议另存到 `data/processed/`，不要覆盖本目录的原始样例。