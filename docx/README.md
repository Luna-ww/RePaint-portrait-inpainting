# 报告目录说明

- `report.tex` / `report.pdf`：最终报告《基于 RePaint 的人像修复实验》，`ctexart`，
  用 XeLaTeX 编译（`xelatex report.tex` 两次）。结构为“写在前面与文件树 → 方法调研及原理 →
  按实验目的组织的 7 组实验 → 取舍和局限 → 数据来源与参考文献”，
  所有数字与图片都来自 `outputs/repaint/results.json` 中的 78 条真实运行记录。
- `figures/`：报告插图 16 张。前 10 张由根目录的 `make_figures.py` 生成：
  `fig_route.png`、`fig_process.png`、`fig_compare.png`、`fig_main_all.png`、`fig_masks.png`、
  `fig_seeds.png`、`fig_resample.png`、`fig_real_ffhq.png`、`fig_synthetic.png`、`fig_noise.png`。
  后 6 张由 `error_figures.py` 从同一批真实结果生成：主方法配对误差、缺失区误差热图、
  图片来源分布、语义遮挡示意与结果、重采样多种子稳定性。
- `experiment-plan.md`：早期的实验计划草稿（其中关于 `data/raw` 的表述已过时，文件开头有变更说明）。
  这是本地过程稿，已由 `.gitignore` 排除，不作为最终仓库内容。

路径、指标与运行记录的完整索引见 `../outputs/README.md`（由 `make_index.py` 生成）。
