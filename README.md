# 基于 RePaint 的人像修复实验

胡语轩｜学号：525071910004

本项目使用课程提供的无条件人像 DDPM，在不训练、不修改网络的情况下，将 RePaint 的“已知像素逐步加噪回注”和重采样机制适配到 250 步人像采样日程，并对主对照、随机种子、遮挡面积与位置、语义遮挡、可见区域噪声、图片来源和计算代价进行了 78 次真实实验。

完整实验报告见 [`docx/report.pdf`](docx/report.pdf)，LaTeX 源码见 [`docx/report.tex`](docx/report.tex)。

## 主要结果

- 全部 78 次正式运行的可见区域最大绝对差均为 0。
- 基础 RePaint 在 8/8 个主配对案例上同时优于“无条件生成后贴回”的 MAE、PSNR 和 SSIM。
- 固定输入只改变随机种子时，差异只出现在缺失区域；大面积遮挡的结果离散度更高。
- 约 3.1% 面积的单侧眼部、鼻子、嘴巴遮挡显示，难度还取决于具体图片及其可见上下文，不存在固定的部位难度排序。
- 在 `image_01_band` 的三个种子上，重采样 `r=4` 均提高 PSNR/SSIM，平均 PSNR 从 15.55 dB 提高到 18.29 dB，耗时约从 34 秒增至 135 秒。
- 模型生成、FFHQ 真实照片和外部 SDXL 合成照片之间存在明显的来源分布差距。

## 运行环境

本机环境为 Windows、Python 3.13、NVIDIA GeForce RTX 5070 Laptop GPU（8 GB）和 PyTorch CUDA 12.8。核心依赖见 [`requirements.txt`](requirements.txt)。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

`weights/celeba256_250000.pt` 约 2.1 GB，未提交到 Git；请从课程官方入口下载并放到 `weights/`。Notebook 默认从该位置读取，也可用 `PORTRAIT_WEIGHTS_PATH` 指定。

## 复现实验与报告

```powershell
# 已有结果会自动跳过
.\.venv\Scripts\python.exe run_experiments.py
.\.venv\Scripts\python.exe rescore_metrics.py
.\.venv\Scripts\python.exe error_figures.py
.\.venv\Scripts\python.exe make_figures.py
.\.venv\Scripts\python.exe make_index.py

cd docx
xelatex report.tex
xelatex report.tex
```

全部 78 次运行的参数、指标、耗时、显存和结果图路径记录在 [`outputs/repaint/results.json`](outputs/repaint/results.json)，图片编号与目录索引见 [`outputs/README.md`](outputs/README.md)。

## 数据与许可

- `outputs/generated_*.png`：由课程模型无条件生成，生成种子为 20261205–20261208。
- `data/raw/real_ffhq_*.png`：5 张 FFHQ 官方公开人像；逐图作者、来源与许可见 `data/raw/README.md` 和 `data/raw/ffhq_selected_metadata.json`。
- `data/raw/synthetic_*.jpg`：5 张 CC BY 4.0 的 AI 合成人像，来源与许可见 `data/raw/README.md` 和 `data/raw/LICENSE-CC-BY-4.0.txt`。

模型权重和第三方代码的来源与许可见课程模板及 `docx/report.pdf` 的参考文献。
