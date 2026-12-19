"""用保存下来的结果图重新计算所有指标（不占用 GPU、不重新采样）。

主实验运行期间 evaluation.py 修正过 SSIM 公式，因此跑完后用它统一重算一遍，
同时也能核对 results.json 里的指标和磁盘上的 PNG 是否一致。
"""

import json

import numpy as np
from PIL import Image

import evaluation
import run_experiments as rx


def main():
    results = rx.load_results()
    window = evaluation._gaussian_window()
    changed = 0
    for key, record in results["runs"].items():
        prediction = np.array(Image.open(rx.ROOT / record["output_path"]).convert("RGB"))
        if record["ref_kind"] == "gen":
            reference = rx.load_gen_reference(record["ref_key"])
        else:
            reference = rx.load_raw_reference(record["ref_key"])
        known_mask = rx.make_known_mask(record["mask"], record.get("ref_key"))
        observed = rx.make_observed(
            reference, known_mask,
            noise_sigma=record.get("noise_sigma", record.get("observed_noise_sigma", 0.0)),
            noise_seed=record.get("noise_seed", 0),
        )
        old_ssim = record.get("missing_ssim")
        record.update(evaluation.visible_error(prediction, observed, known_mask))
        record.update(evaluation.missing_metrics(prediction, reference, known_mask, window))
        record["rescored"] = True
        if old_ssim != record["missing_ssim"]:
            changed += 1
    rx.save_results(results)
    print(f"rescored {len(results['runs'])} runs, ssim changed for {changed}")


if __name__ == "__main__":
    main()
