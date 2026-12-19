"""评价指标：只在这里比较“修复结果”和“参考图 / 输入图”。

所有图片都是 uint8（HWC，0..255）。掩码约定：1 可见，0 缺损。
- 可见区域指标回答“有没有动到不该动的像素”；
- 缺损区域指标（需要完整参考图）回答“补出来的内容离原图有多远”。
"""

import numpy as np
import torch
import torch.nn.functional as F


def _gaussian_window(size=11, sigma=1.5, device="cpu"):
    coords = torch.arange(size, dtype=torch.float32, device=device) - (size - 1) / 2
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    return (g[:, None] @ g[None, :])[None, None].repeat(3, 1, 1, 1)  # [3,1,k,k]


def ssim_map(image_a, image_b, window):
    """逐像素的 SSIM 图（对 RGB 三个通道取平均），输入为 [1,3,H,W] 的 0..255 浮点张量。"""
    a = image_a.float()
    b = image_b.float()
    c1 = (0.01 * 255) ** 2
    c2 = (0.03 * 255) ** 2

    def filt(t):
        t = F.pad(t, (5, 5, 5, 5), mode="replicate")
        return F.conv2d(t, window, groups=3)

    mu_a, mu_b = filt(a), filt(b)
    # 下面三个量都是方差/协方差（已经带平方），所以分母里直接相加再加 c2。
    sigma_a = filt(a * a) - mu_a ** 2
    sigma_b = filt(b * b) - mu_b ** 2
    sigma_ab = filt(a * b) - mu_a * mu_b
    ssim_per_channel = ((2 * mu_a * mu_b + c1) * (2 * sigma_ab + c2)) / (
        (mu_a ** 2 + mu_b ** 2 + c1) * (sigma_a + sigma_b + c2)
    )
    return ssim_per_channel.mean(dim=1)[0]  # [H,W]


def _to_tensor(image_uint8):
    t = torch.from_numpy(np.asarray(image_uint8).astype(np.float32)).permute(2, 0, 1)[None]
    return t


def visible_error(prediction, observed, known_mask):
    """可见区域：预测和输入（obs）之间的像素差。理想情况全为 0。"""
    known = np.asarray(known_mask) > 0
    diff = np.abs(np.asarray(prediction, dtype=np.int16) - np.asarray(observed, dtype=np.int16))
    values = diff[known]
    return {
        "visible_max_abs_diff": int(values.max()) if values.size else 0,
        "visible_mean_abs_diff": float(values.mean()) if values.size else 0.0,
        "visible_changed_ratio": float((values > 0).mean()) if values.size else 0.0,
    }


def missing_metrics(prediction, reference, known_mask, ssim_window=None):
    """缺损区域：预测和完整参考图之间的误差（只在 mask==0 的像素上统计）。"""
    missing = np.asarray(known_mask) == 0
    pred = np.asarray(prediction, dtype=np.float64)
    ref = np.asarray(reference, dtype=np.float64)
    diff = pred[missing] - ref[missing]
    mse = float(np.mean(diff ** 2))
    mae = float(np.mean(np.abs(diff)))
    psnr = float("inf") if mse == 0 else float(10 * np.log10(255.0 ** 2 / mse))

    if ssim_window is None:
        ssim_window = _gaussian_window()
    ssim_map_values = ssim_map(_to_tensor(prediction), _to_tensor(reference), ssim_window).numpy()
    ssim_missing = float(ssim_map_values[missing].mean())

    return {
        "missing_mae": round(mae, 3),
        "missing_rmse": round(mse ** 0.5, 3),
        "missing_psnr": round(psnr, 3),
        "missing_ssim": round(ssim_missing, 4),
    }


def pairwise_difference(images, known_mask):
    """多张结果之间的差异：分别统计缺损区域和可见区域的平均两两像素差与标准差。"""
    stack = np.stack([np.asarray(im, dtype=np.float32) for im in images], axis=0)  # [K,H,W,3]
    known = np.asarray(known_mask) > 0
    missing = ~known
    n = stack.shape[0]
    pairwise_missing, pairwise_visible = [], []
    for a in range(n):
        for b in range(a + 1, n):
            diff = np.abs(stack[a] - stack[b])
            pairwise_missing.append(diff[missing].mean())
            pairwise_visible.append(diff[known].mean())
    return {
        "num_results": n,
        "missing_pairwise_mae_mean": round(float(np.mean(pairwise_missing)), 3) if pairwise_missing else 0.0,
        "missing_pairwise_mae_min": round(float(np.min(pairwise_missing)), 3) if pairwise_missing else 0.0,
        "missing_pairwise_mae_max": round(float(np.max(pairwise_missing)), 3) if pairwise_missing else 0.0,
        "visible_pairwise_mae_mean": round(float(np.mean(pairwise_visible)), 3) if pairwise_visible else 0.0,
        "missing_pixel_std_mean": round(float(stack.std(axis=0)[missing].mean()), 3),
        "visible_pixel_std_max": round(float(stack.std(axis=0)[known].max()), 3),
    }
