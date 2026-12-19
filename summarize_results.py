"""把 outputs/repaint/results.json 汇总成写报告要用的几张小表（只读，不改数据）。"""

import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

import evaluation
import run_experiments as rx

ROOT = rx.ROOT


def main():
    results = json.loads((ROOT / "outputs" / "repaint" / "results.json").read_text(encoding="utf-8"))
    runs = results["runs"]
    print("meta:", results["meta"])
    print("total runs:", len(runs))

    def rec(key):
        return runs[key]

    def img(key):
        return np.array(Image.open(ROOT / runs[key]["output_path"]).convert("RGB"))

    def row(key):
        r = rec(key)
        return (f"{key:38s} MAE={r['missing_mae']:6.2f} PSNR={r['missing_psnr']:5.2f} "
                f"SSIM={r['missing_ssim']:.4f} visMax={r['visible_max_abs_diff']} "
                f"t={r['elapsed_sec']:6.1f}s calls={r['model_calls']:4d} peak={r['peak_mem_mb']:.0f}MB")

    print("\n=== counts / timing by group ===")
    groups = {}
    for k, r in runs.items():
        groups.setdefault(r["group"], []).append(r)
    for g, items in groups.items():
        print(f"{g:16s} n={len(items):2d} t_mean={np.mean([i['elapsed_sec'] for i in items]):6.1f}s "
              f"t_range=({min(i['elapsed_sec'] for i in items):.1f},{max(i['elapsed_sec'] for i in items):.1f}) "
              f"peak_max={max(i['peak_mem_mb'] for i in items):.0f}MB "
              f"visMax_max={max(i['visible_max_abs_diff'] for i in items)}")

    print("\n=== main: baseline_paste vs base_repaint ===")
    for mask in ["center", "band"]:
        base_vals, paste_vals = [], []
        for i in range(4):
            pk = f"baseline_paste/image_{i:02d}_{mask}"
            rk = f"base_repaint/image_{i:02d}_{mask}"
            print(row(pk)); print(row(rk))
            paste_vals.append([rec(pk)["missing_mae"], rec(pk)["missing_psnr"], rec(pk)["missing_ssim"]])
            base_vals.append([rec(rk)["missing_mae"], rec(rk)["missing_psnr"], rec(rk)["missing_ssim"]])
        for name, vals in [("paste", paste_vals), ("repaint", base_vals)]:
            arr = np.array(vals)
            print(f"  {mask} {name:7s} mean±std: MAE {arr[:,0].mean():.2f}±{arr[:,0].std(ddof=0):.2f} "
                  f"PSNR {arr[:,1].mean():.2f}±{arr[:,1].std(ddof=0):.2f} "
                  f"SSIM {arr[:,2].mean():.4f}±{arr[:,2].std(ddof=0):.4f}")

    print("\n=== masks (image_00 & image_02, seed=1000+idx) ===")
    for mask in ["small", "eyes", "band", "side", "center", "large"]:
        ratio = float((rx.make_known_mask(mask) == 0).mean() * 100)
        for i in [0, 2]:
            key = f"masks/image_{i:02d}_{mask}" if mask not in ("center", "band") else f"base_repaint/image_{i:02d}_{mask}"
            r = rec(key)
            print(f"{mask:7s} miss={ratio:5.2f}% image_{i:02d} {row(key)}")

    print("\n=== seeds: pairwise differences ===")
    def pairwise(case, keys, mask_name):
        known = rx.make_known_mask(mask_name)
        imgs = [img(k) for k in keys]
        stats = evaluation.pairwise_difference(imgs, known)
        for k in keys:
            print("   ", row(k))
        print(f"  {case}: {stats}")
        return stats

    c_keys = [f"seeds/image_00_center_s{s}" for s in [1000, 1001, 1002, 1003]]
    b_keys = ["seeds/image_02_band_s1000", "seeds/image_02_band_s1001", "base_repaint/image_02_band", "seeds/image_02_band_s1003"]
    s_keys = ["masks/image_00_small"] + [f"seeds_masks/image_00_small_s{s}" for s in [1001, 1002, 1003]]
    l_keys = ["masks/image_00_large"] + [f"seeds_masks/image_00_large_s{s}" for s in [1001, 1002, 1003]]
    pairwise("image_00_center", c_keys, "center")
    pairwise("image_02_band", b_keys, "band")
    if all(k in runs for k in s_keys):
        pairwise("image_00_small", s_keys, "small")
    if all(k in runs for k in l_keys):
        pairwise("image_00_large", l_keys, "large")

    # 同种子重跑的逐像素核对
    a = ROOT / runs["base_repaint/image_00_center"]["output_path"]
    b = ROOT / runs["seeds/image_00_center_s1000"]["output_path"]
    ha = hashlib.sha256(a.read_bytes()).hexdigest()
    hb = hashlib.sha256(b.read_bytes()).hexdigest()
    ia = np.array(Image.open(a)); ib = np.array(Image.open(b))
    print(f"\n=== same-seed repeat: sha match={ha == hb}, max pixel diff={int(np.abs(ia.astype(int) - ib.astype(int)).max())} ===")

    print("\n=== visible_noise ===")
    for k in runs:
        if k.startswith("visible_noise/"):
            print(row(k))

    print("\n=== raw_sources ===")
    for k in runs:
        if k.startswith("raw_sources/"):
            print(row(k))

    print("\n=== resample ===")
    for k in ["base_repaint/image_00_center", "resample_r2/image_00_center", "resample_r4/image_00_center",
              "resample_r10/image_00_center", "base_repaint/image_01_band", "resample_r4/image_01_band"]:
        if k in runs:
            r = rec(k)
            print(f"{k:30s} r={r['jump_n_sample']:2d} calls={r['model_calls']:4d} t={r['elapsed_sec']:6.1f}s "
                  f"peak={r['peak_mem_mb']:.0f}MB MAE={r['missing_mae']:6.2f} PSNR={r['missing_psnr']:5.2f} SSIM={r['missing_ssim']:.4f}")

    print("\n=== semantic masks (one_eye / nose / mouth) ===")
    for ref in ["image_00", "image_02"]:
        for mask in ["one_eye", "nose", "mouth"]:
            k = f"semantic_masks/{ref}_{mask}"
            if k in runs:
                r = rec(k)
                print(f"{ref}_{mask:7s} MAE={r['missing_mae']:6.2f} PSNR={r['missing_psnr']:5.2f} "
                      f"SSIM={r['missing_ssim']:.4f} visMax={r['visible_max_abs_diff']}")

    print("\n=== resample stability: image_01_band, seeds 1000/1001/1002 ===")
    stability = {
        1: ["resample_stability/image_01_band_r1_s1000", "base_repaint/image_01_band",
            "resample_stability/image_01_band_r1_s1002"],
        4: ["resample_stability/image_01_band_r4_s1000", "resample_r4/image_01_band",
            "resample_stability/image_01_band_r4_s1002"],
    }
    for repeat, keys in stability.items():
        if all(k in runs for k in keys):
            vals = [runs[k] for k in keys]
            print(f"r={repeat}: mean MAE={np.mean([v['missing_mae'] for v in vals]):.2f}, "
                  f"PSNR={np.mean([v['missing_psnr'] for v in vals]):.2f}, "
                  f"SSIM={np.mean([v['missing_ssim'] for v in vals]):.4f}, "
                  f"time={np.mean([v['elapsed_sec'] for v in vals]):.1f}s")

    # 每张主实验结果的耗时统计
    times = [rec(k)["elapsed_sec"] for k in runs if k.startswith("base_repaint/")]
    print(f"\nbase_repaint elapsed: mean={np.mean(times):.2f} std={np.std(times):.2f} "
          f"min={min(times):.2f} max={max(times):.2f} sec/step={np.mean(times)/250:.4f}")


if __name__ == "__main__":
    main()
