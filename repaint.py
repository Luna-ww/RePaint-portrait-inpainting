"""RePaint 风格的人像修复：在预训练无条件扩散模型的采样循环里注入可见像素。

用法（接在课程 Notebook 第 2 节之后，模型 make_schedule/sample 已定义）：

    import repaint
    schedule = make_schedule(250, DEVICE)
    pred = repaint.repaint(model, observed, known_mask, schedule, seed=1000, device=DEVICE)

约定与课程 Notebook 完全一致：
- 图像张量形状 [N, 3, 256, 256]，float32，取值范围 [-1, 1]；
- known_mask 为 1 表示可见（必须保留），为 0 表示缺损（需要生成）；
- schedule 由 Notebook 中的 make_schedule(steps, device) 生成，
  schedule["model_timesteps"][i] 是该档对应的原始训练时间编号（0..999），
  schedule["alpha_bar"][i] 是该档的累计信号比例。

整个文件只改“怎么走采样路线”，不改模型权重，也不要求模型认识掩码。
"""

import math
import numpy as np
import torch

# ---------------------------------------------------------------------------
# 1. 图像与掩码的格式转换
# ---------------------------------------------------------------------------

def image_to_tensor(image_uint8, device="cuda"):
    """uint8 图片（HWC，0..255）→ 模型用的 float32 张量（[1,3,256,256]，-1..1）。"""
    array = np.asarray(image_uint8, dtype=np.float32) / 127.5 - 1.0
    tensor = torch.from_numpy(array).permute(2, 0, 1)[None]  # HWC -> NCHW
    return tensor.to(device=device, dtype=torch.float32)


def tensor_to_uint8(tensor):
    """模型输出的 float32 张量（[1,3,256,256] 或 [3,256,256]，-1..1）→ uint8 图片（HWC）。"""
    array = tensor.detach().float().cpu().numpy()
    if array.ndim == 4:
        array = array[0]
    array = np.transpose(array, (1, 2, 0))  # CHW -> HWC
    return ((array + 1.0) * 127.5).round().clip(0, 255).astype(np.uint8)


def mask_to_tensor(known_mask, device="cuda"):
    """二维掩码（1 可见 / 0 缺损）→ [1,1,256,256] 的 float32 张量，方便按像素相乘。"""
    array = np.asarray(known_mask, dtype=np.float32)
    tensor = torch.from_numpy(array)[None, None]  # H,W -> 1,1,H,W
    return tensor.to(device=device, dtype=torch.float32)


# ---------------------------------------------------------------------------
# 2. 采样路线：什么时候向下走一步，什么时候退回更高噪声档
# ---------------------------------------------------------------------------

def build_repaint_path(steps, jump_length=10, jump_n_sample=1):
    """生成 RePaint 的“路线表”。

    把采样日程的 steps 个噪声档从高到低编号：steps-1, steps-2, ..., 0，
    再用 -1 表示最终的干净图像（alpha=1）。路线表是一串动作：

    - ("down", i)：在当前处于第 i 档时，调用一次模型，把图像从第 i 档去噪到第 i-1 档；
    - ("up", lo, hi)：把当前图像从较低的噪声档 lo 加噪退回到较高的噪声档 hi。

    不重采样（jump_n_sample=1）时，路线就是单纯的 steps-1 → ... → 0 → 干净图像。
    重采样（jump_n_sample=r>1）时，把整条下降路线按 jump_length 切成若干小段；
    每走完一小段，就用 "up" 退回这一段的起点，把同一小段再走一遍，一共走 r 遍。
    模型调用次数因此约为 steps * r。
    """
    steps = int(steps)
    jump_length = int(jump_length)
    jump_n_sample = int(jump_n_sample)
    if steps < 2:
        raise ValueError("steps 至少为 2")
    if jump_length < 1 or jump_n_sample < 1:
        raise ValueError("jump_length 和 jump_n_sample 至少为 1")

    if jump_n_sample == 1 or jump_length >= steps:
        # 不重采样：一路向下走到底。
        return [("down", i) for i in range(steps - 1, -1, -1)]

    # 每一小段的起点档位：steps-1, steps-1-L, steps-1-2L, ...，最后补上终点 -1。
    bounds = list(range(steps - 1, -1, -jump_length)) + [-1]
    path = []
    for index in range(len(bounds) - 1):
        hi, lo = bounds[index], bounds[index + 1]  # 本段从 hi 档走到 lo 档（lo 可能是 -1）
        for repeat in range(jump_n_sample):
            if repeat > 0:
                path.append(("up", lo, hi))  # 先退回本段起点
            for i in range(hi, lo, -1):
                path.append(("down", i))  # 再一段一段向下走
    return path


# ---------------------------------------------------------------------------
# 3. 单步反向去噪（和 Notebook 的 sample() 完全相同的一步）
# ---------------------------------------------------------------------------

def _reverse_step_one(model, x, i, schedule, generator):
    """调用一次模型，把 [N,3,256,256] 的 x 从第 i 档去噪到第 i-1 档。"""
    count = x.shape[0]
    t = schedule["model_timesteps"][i].expand(count)
    eps, var_values = model(x, t).float().chunk(2, dim=1)

    alpha = schedule["alpha_bar"][i]
    # 用预测噪声反推本步的干净图像估计（和 Notebook 第 2.3 节第 2 步一致）。
    x0 = (x / alpha.sqrt() - (1 / alpha - 1).sqrt() * eps).clamp(-1, 1)
    # 方差参数与 Notebook 第 2.3 节第 3 步一致。
    frac = (var_values + 1) / 2
    logvar = (
        frac * schedule["betas"][i].log()
        + (1 - frac) * schedule["posterior_logvar"][i]
    )
    mean = schedule["mean_coef_x0"][i] * x0 + schedule["mean_coef_xt"][i] * x
    if i == 0:
        # 最后一步到干净图像，不再加随机扰动。
        return mean
    noise = torch.randn(x.shape, device=x.device, dtype=x.dtype, generator=generator)
    return mean + torch.exp(0.5 * logvar) * noise


def _noisy_known_pixels(clean_image, alpha, generator):
    """把可见区域的干净图像加噪到累计信号比例 alpha 的那一档。"""
    if alpha >= 1.0:
        return clean_image  # 干净图像：原样返回，不再加噪
    noise = torch.randn(clean_image.shape, device=clean_image.device,
                        dtype=clean_image.dtype, generator=generator)
    return alpha.sqrt() * clean_image + (1 - alpha).sqrt() * noise


def _noise_up(x, alpha_from, alpha_to, generator):
    """把已经是 alpha_from 档的图像加噪退回到噪声更大的 alpha_to 档（alpha_to < alpha_from）。

    这是训练时前向加噪链条上的一步：x_新 = sqrt(alpha_to/alpha_from) * x + sqrt(1-alpha_to/alpha_from) * 噪声。
    """
    ratio = alpha_to / alpha_from
    noise = torch.randn(x.shape, device=x.device, dtype=x.dtype, generator=generator)
    return ratio.sqrt() * x + (1 - ratio).sqrt() * noise


# ---------------------------------------------------------------------------
# 4. 对外的主函数：RePaint 修复
# ---------------------------------------------------------------------------

@torch.no_grad()
def repaint(model, observed, known_mask, schedule, seed=0, device="cuda",
            jump_length=10, jump_n_sample=1, progress=None, capture=None):
    """用 RePaint 思路修复一张（或一批）带掩码的图像。

    输入：
      observed   —— uint8 图片 HWC（可见区域是真实像素，缺损区域只是占位色，不会被使用）
      known_mask —— 二维 0/1 掩码，1 可见，0 缺损
      schedule   —— make_schedule(steps, device) 返回的字典
      seed       —— 随机种子，控制初始噪声与每一步的随机扰动
      jump_n_sample —— 重采样遍数 r；1 表示不重采样，只走一遍
      capture    —— 可选字典；若给出，就在每次“down i”完成拼接后把画布快照存进 capture[i]，
                    用于观察中间状态，不影响计算结果
    输出：
      uint8 图片（HWC），可见区域严格等于 observed 的可见像素。
    """
    steps = int(schedule["model_timesteps"].shape[0])
    alpha_bar = schedule["alpha_bar"]
    # 结果统一用 CPU float 保存即可，这里按输入决定设备。
    device = torch.device(device) if not isinstance(device, torch.device) else device

    clean = image_to_tensor(observed, device)       # [1,3,256,256] 可见像素的干净版本
    mask = mask_to_tensor(known_mask, device)       # [1,1,256,256] 1=可见 0=缺损

    generator = torch.Generator(device=device).manual_seed(int(seed))
    # 起点：一整张标准高斯噪声，位于最高噪声档 steps-1。
    x = torch.randn(clean.shape, device=device, dtype=torch.float32, generator=generator)

    path = build_repaint_path(steps, jump_length=jump_length, jump_n_sample=jump_n_sample)
    total = len(path)
    for position, action in enumerate(path):
        if action[0] == "up":
            # 重采样：把当前画布（含已补好的缺损区域）加噪退回更高的噪声档。
            _, lo, hi = action
            alpha_from = 1.0 if lo < 0 else alpha_bar[lo]
            alpha_to = alpha_bar[hi]
            x = _noise_up(x, alpha_from, alpha_to, generator)
        else:
            _, i = action
            # 第一步：模型沿反向过程给出候选的下一状态（只有缺损区域会被采纳）。
            x_generated = _reverse_step_one(model, x, i, schedule, generator)
            # 第二步：把可见像素加噪到“下一状态”对应的噪声档，作为可见区域的答案。
            alpha_next = 1.0 if i == 0 else alpha_bar[i - 1]
            x_known = _noisy_known_pixels(clean, alpha_next, generator)
            # 第三步：按掩码拼接。1 的位置取可见像素的带噪版本，0 的位置取模型生成。
            x = mask * x_known + (1.0 - mask) * x_generated
            # capture 的键是想要截图的档位编号（值为 None）；只记录第一次走到该档时的画面。
            if capture is not None and i in capture and capture[i] is None:
                capture[i] = tensor_to_uint8(x)
        if progress is not None:
            progress(position + 1, total)

    if not torch.isfinite(x).all():
        raise RuntimeError("修复结果出现了 NaN / Inf")
    return tensor_to_uint8(x.clamp(-1, 1))


def paste_visible(generated_uint8, observed_uint8, known_mask):
    """最朴素的对照：把无条件生成图直接贴到缺损区域，保留原来的可见像素。"""
    result = np.array(generated_uint8, dtype=np.uint8, copy=True)
    visible = np.asarray(known_mask) > 0
    result[visible] = np.asarray(observed_uint8, dtype=np.uint8)[visible]
    return result
