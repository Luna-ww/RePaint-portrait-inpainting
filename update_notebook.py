"""把第 5 节的实现代码、演示和结果汇总写进 portrait-inpainting.ipynb，并真实执行这些新单元。

做法：
- 先备份原 notebook 到 outputs/backup/；
- 起一个 Jupyter 内核，把前面已有的代码单元（定义模型、加载权重、make_schedule、sample、
  制作遮挡样例）静默执行一遍，让内核进入“刚运行完第 4 节”的状态；
- 只对新增 / 修改的单元执行并把输出（文字、图片）写回 notebook。
原来的第 1–4 节和输出保持不变（只把第 4 节注释里的旧图片路径改成现在的文件名）。

第 5 节里嵌入的 repaint.py / evaluation.py 代码在运行时直接从项目根目录读取，
所以 Notebook 里的实现和脚本永远是同一份。
"""

import shutil
import time
from pathlib import Path

import nbformat
from jupyter_client import KernelManager

ROOT = Path(__file__).resolve().parent
NOTEBOOK = ROOT / "portrait-inpainting.ipynb"
BACKUP = ROOT / "outputs" / "backup" / NOTEBOOK.name

# ---------------------------------------------------------------------------
# 新单元的文字内容
# ---------------------------------------------------------------------------

METHOD_MD = """### 5.1 我用的方法：RePaint——每一步都把可见像素“拼回去”

预训练模型只会从纯噪声洗出一张随机的人脸：它不认识掩码，也不知道要修的是哪张图。RePaint 的做法是**不训练、不改模型，只改采样循环**：

- 走一步时，模型照常根据当前图预测噪声、算出下一状态的候选 `x_generated`（整张图）；
- 同时，把**原图的可见像素**按同样的加噪公式，加噪到“下一状态对应的噪声档位”，得到 `x_known`；
- 然后用掩码拼接：可见位置（mask=1）取 `x_known`，缺损位置（mask=0）取 `x_generated`。

这样在每一个时间步里，缺损区由模型生成，可见区则是“原图在这一档噪声下的样子”。模型每一步看到的都是带有真实周边线索的整图，所以会顺着发丝、脸型、嘴角这些线索去补。到最后一步（i=0）时，下一状态就是干净图像，可见区的 `x_known` 就是原图像素本身，因此**输出在可见区域与输入逐像素相同**。

**重采样（`jump_n_sample=r`）**：把从噪声到图像的 250 步路线每 10 步切成一小段；每走完一小段，就用前向加噪公式把整张图退回到这一段的起点，再重走一遍，共走 r 遍（路线表由 `build_repaint_path` 生成）。这给模型更多“重描”边界的机会，代价是模型调用次数和耗时大约变成 r 倍。

下面两个代码单元分别是修复方法（与项目根目录 `repaint.py` 相同）和评价指标（与 `evaluation.py` 相同）。对照方法是“先生成再贴回”：用模型无条件生成一张新人脸，再把可见像素直接贴回去。

统一的图片编号与文件路径见项目根目录的 `outputs/README.md`（由 `make_index.py` 生成）：14 张图的编号为 `image_00..03`（模型生成）、`real_ffhq_01..05`（FFHQ 真实照片）、`synthetic_01..05`（SDXL 合成人像）；任意一张图的遮挡样例都在 `outputs/occlusion_examples/<id>_<mask>_observed.png`（及 `_known_mask.png`、`_reference.png`），修复结果在 `outputs/repaint/<实验组>/<case_id>.png`。"""

DEMO_CODE = """# 接在第 4 节之后：用上面定义的 RePaint 代码修复第一个遮挡样例 image_00_center
# （image_00 = outputs/generated_00.png；遮挡输入与掩码在 outputs/occlusion_examples/ 下）
STEPS = 250
schedule = make_schedule(STEPS, DEVICE)

def repair(observed, known_mask, seed=1000, jump_length=10, jump_n_sample=1):
    \"\"\"用 RePaint 修复一张图：只接收遮挡图和掩码；seed 控制随机性，jump_n_sample 是重采样遍数 r。\"\"\"
    return repaint(model, observed, known_mask, schedule, seed=seed,
                   device=DEVICE, jump_length=jump_length, jump_n_sample=jump_n_sample)

example = occlusion_examples[0]   # id = image_00_center
started = time.perf_counter()
prediction = repair(example["observed"], example["known_mask"], seed=1000)
if DEVICE == "cuda":
    torch.cuda.synchronize()  # 等 GPU 算完再停表
elapsed = time.perf_counter() - started
print(f"{example['id']}：耗时 {elapsed:.1f} 秒")
print("可见区域与输入的最大像素差：",
      visible_error(prediction, example["observed"], example["known_mask"])["visible_max_abs_diff"])
print("缺损区域指标（对照参考图）：",
      missing_metrics(prediction, example["reference"], example["known_mask"]))

# 并排展示：参考图 / 遮挡输入 / RePaint 结果 / 缺损区误差热图
diff_map = np.abs(prediction.astype(np.int16) - example["reference"].astype(np.int16)).sum(axis=2)
fig, axes = plt.subplots(1, 4, figsize=(16, 4))
for ax, image, title in zip(axes, [example["reference"], example["observed"], prediction],
                            ["Reference", "Observed input", "RePaint (seed=1000)"]):
    ax.imshow(image); ax.set_title(title); ax.axis("off")
axes[3].imshow(diff_map, cmap="magma", vmin=0, vmax=255)
axes[3].set_title("|pred - reference| (sum over RGB)"); axes[3].axis("off")
plt.tight_layout()
plt.show()"""

SEEDS_MD = """### 5.2 同一遮挡、不同随机种子

输入、掩码和其余配置都不变，只把随机种子换成 1001、1002、1003 再各修一次。
可见区域应当完全不变；缺损区域会变成什么、彼此差多少，是报告第 3、5 题关心的现象。"""

SEEDS_CODE = """seed_results = {1000: prediction}
for seed in [1001, 1002, 1003]:
    started = time.perf_counter()
    seed_results[seed] = repair(example["observed"], example["known_mask"], seed=seed)
    if DEVICE == "cuda":
        torch.cuda.synchronize()
    print(f"seed={seed}: {time.perf_counter() - started:.1f} 秒")

known = example["known_mask"] > 0
stack = np.stack([seed_results[s].astype(np.float32) for s in [1000, 1001, 1002, 1003]])
std_map = np.where(known, 0.0, stack.std(axis=0).mean(axis=2))
stats = pairwise_difference([seed_results[s] for s in [1000, 1001, 1002, 1003]], example["known_mask"])
print("4 个种子的两两差异：", stats)

fig, axes = plt.subplots(1, 5, figsize=(20, 4))
for ax, seed in zip(axes[:4], [1000, 1001, 1002, 1003]):
    ax.imshow(seed_results[seed]); ax.set_title(f"seed={seed}"); ax.axis("off")
axes[4].imshow(std_map, cmap="magma", vmin=0, vmax=60)
axes[4].set_title("std over 4 seeds (visible region set to 0)"); axes[4].axis("off")
plt.tight_layout()
plt.show()"""

RESULTS_MD = """### 5.3 批量实验与汇总结果

完整实验由 `run_experiments.py` 批量运行（共 68 次）：先生成再贴回、基础 RePaint（r=1）、重采样 r=2/4/10、多种子对照、遮挡位置与面积（6 种掩码）、可见区域带噪、以及 10 张外部人像（5 张 FFHQ 真实照片 + 5 张 SDXL 合成人像）。

- 每次运行的参数、指标、耗时和峰值显存记录在 `outputs/repaint/results.json`；
- 结果图在 `outputs/repaint/<实验组>/<case_id>.png`；
- 全部路径的索引在 `outputs/README.md`（`python make_index.py` 生成）；
- 报告用的汇总图由 `make_figures.py` 生成到 `docx/figures/`；
- 若要复现整批实验：在项目根目录运行 `python run_experiments.py`。

下面的单元格读取记录，打印主对比表并展示几张汇总图。"""

RESULTS_CODE = """import json
from PIL import Image as PILImage

results = json.loads((OUTPUT_DIR / "repaint" / "results.json").read_text(encoding="utf-8"))
runs = results["runs"]
print(f"共 {len(runs)} 次运行；设备 {results['meta'].get('gpu')}；采样步数 {results['meta'].get('steps')}；"
      f"重采样段长 jump_length={results['meta'].get('jump_length')}")

print("\\n主对比（4 张生成人像；缺损区指标对照参考图，可见区最大差对照输入图）：")
for mask in ["center", "band"]:
    for i in range(4):
        for prefix, label in [("baseline_paste", "先生成再贴回"), ("base_repaint", "RePaint r=1")]:
            r = runs[f"{prefix}/image_{i:02d}_{mask}"]
            print(f"  {mask:6s} image_{i:02d} {label:8s} PSNR={r['missing_psnr']:5.2f} dB  SSIM={r['missing_ssim']:.3f}  "
                  f"MAE={r['missing_mae']:5.2f}  可见区最大差={r['visible_max_abs_diff']}  耗时={r['elapsed_sec']:.1f} s")

for name in ["fig_compare.png", "fig_masks.png", "fig_seeds.png", "fig_resample.png", "fig_real_ffhq.png"]:
    path = PROJECT_ROOT / "docx" / "figures" / name
    if path.exists():
        fig, ax = plt.subplots(figsize=(12, 7))
        ax.imshow(PILImage.open(path)); ax.axis("off"); ax.set_title(name, fontsize=10)
        plt.tight_layout(); plt.show(); plt.close(fig)"""


# ---------------------------------------------------------------------------
# 内核执行工具
# ---------------------------------------------------------------------------

class NotebookExecutor:
    def __init__(self):
        self.km = KernelManager(kernel_name="project2-repaint")
        self.km.start_kernel(cwd=str(ROOT))
        self.kc = self.km.client()
        self.kc.start_channels()
        self.kc.wait_for_ready(timeout=120)

    def close(self):
        try:
            self.kc.stop_channels()
            self.km.shutdown_kernel(now=True)
        except Exception:
            pass

    def execute(self, code, timeout=900, capture=True):
        msg_id = self.kc.execute(code, allow_stdin=False, store_history=True)
        outputs = []
        error = None
        reply = None
        deadline = time.time() + timeout
        while reply is None:
            remaining = deadline - time.time()
            if remaining <= 0:
                raise TimeoutError("cell execution timed out")
            msg = self.kc.get_iopub_msg(timeout=remaining)
            if msg["parent_header"].get("msg_id") != msg_id:
                continue
            msg_type, content = msg["msg_type"], msg["content"]
            if msg_type == "status" and content["execution_state"] == "idle":
                reply = self.kc.get_shell_msg(timeout=30)
                break
            if not capture:
                continue
            if msg_type == "stream":
                if outputs and outputs[-1].output_type == "stream" and outputs[-1].name == content["name"]:
                    outputs[-1].text += content["text"]
                else:
                    outputs.append(nbformat.v4.new_output("stream", name=content["name"], text=content["text"]))
            elif msg_type in ("display_data", "execute_result"):
                out = nbformat.v4.new_output(msg_type, data=content["data"],
                                             metadata=content.get("metadata", {}))
                if msg_type == "execute_result":
                    out["execution_count"] = content.get("execution_count")
                outputs.append(out)
            elif msg_type == "error":
                error = content
                outputs.append(nbformat.v4.new_output("error", ename=content["ename"],
                                                       evalue=content["evalue"], traceback=content["traceback"]))
        if error is not None:
            raise RuntimeError(f"cell failed: {error['ename']}: {error['evalue']}\n" + "\n".join(error["traceback"]))
        return outputs, reply


def main():
    BACKUP.parent.mkdir(parents=True, exist_ok=True)
    if not BACKUP.exists():
        shutil.copy2(NOTEBOOK, BACKUP)
        print("backup ->", BACKUP)
    else:
        print("backup already exists ->", BACKUP)

    # 从备份恢复一份干净的原始 notebook 再改（重复运行本脚本也不会把新单元叠加两遍）
    nb = nbformat.read(BACKUP, as_version=4)
    assert nb.cells[17].cell_type == "markdown" and nb.cells[18].cell_type == "code"
    assert nb.cells[19].cell_type == "markdown" and "报告中需要讨论的问题" in nb.cells[19].source

    # 修正第 4 节注释里的旧图片路径（data/raw 现在是 real_ffhq_*.png 与 synthetic_*.jpg）
    old = '例如 [PROJECT_ROOT / "data/raw/portrait_01.jpg"]'
    new = '例如 [PROJECT_ROOT / "data/raw/real_ffhq_01.png"]'
    assert old in nb.cells[14].source
    nb.cells[14].source = nb.cells[14].source.replace(old, new)

    # 第 5 节嵌入的实现代码：直接读取项目根目录里的模块源码，保证 Notebook 与脚本一致
    repaint_source = (ROOT / "repaint.py").read_text(encoding="utf-8")
    evaluation_source = (ROOT / "evaluation.py").read_text(encoding="utf-8")

    new_cells = [
        nbformat.v4.new_markdown_cell(METHOD_MD),                      # 18
        nbformat.v4.new_code_cell(repaint_source),                     # 19 修复方法实现
        nbformat.v4.new_code_cell(evaluation_source),                  # 20 评价指标
        nbformat.v4.new_code_cell(DEMO_CODE),                          # 21 单样例演示
        nbformat.v4.new_markdown_cell(SEEDS_MD),                       # 22
        nbformat.v4.new_code_cell(SEEDS_CODE),                         # 23
        nbformat.v4.new_markdown_cell(RESULTS_MD),                     # 24
        nbformat.v4.new_code_cell(RESULTS_CODE),                       # 25
    ]
    # 原第 18 格是空代码格：用新单元整体替换它
    nb.cells[18:19] = new_cells
    questions_index = [i for i, c in enumerate(nb.cells) if "报告中需要讨论的问题" in c.source][0]
    print("cell layout:")
    for i in range(17, questions_index + 1):
        print(f"  {i:2d} {nb.cells[i].cell_type:9s} {nb.cells[i].source[:34]!r}")

    demo_cell = nb.cells[21]
    seeds_cell = nb.cells[23]
    results_cell = nb.cells[25]

    ex = NotebookExecutor()
    try:
        print("setup: executing existing cells 2,4,6,8,10 silently ...", flush=True)
        for i in [2, 4, 6, 8, 10]:
            ex.execute(nb.cells[i].source, capture=False, timeout=300)
        # 第 4 节单元格 14 需要上一节生成的 images 变量；这里直接从磁盘读入同名图片
        ex.execute("images = [np.array(Image.open(OUTPUT_DIR / f'generated_{i:02d}.png')) for i in range(4)]",
                   capture=False)
        ex.execute(nb.cells[14].source, capture=False, timeout=300)
        print("setup done", flush=True)

        for name, cell in [("5.1 implementation (repaint.py)", nb.cells[19]),
                           ("5.1 evaluation (evaluation.py)", nb.cells[20]),
                           ("5.1 demo", demo_cell), ("5.2 seeds", seeds_cell), ("5.3 results", results_cell)]:
            print("executing", name, "...", flush=True)
            started = time.time()
            outputs, reply = ex.execute(cell.source, timeout=1200)
            cell.outputs = outputs
            cell.execution_count = reply["content"].get("execution_count")
            nbformat.write(nb, NOTEBOOK)
            print(f"  {name} done in {time.time() - started:.1f}s, "
                  f"outputs={[o.output_type for o in outputs]}", flush=True)
    finally:
        ex.close()
    print("notebook updated:", NOTEBOOK)


if __name__ == "__main__":
    main()
