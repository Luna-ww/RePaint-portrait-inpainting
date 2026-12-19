"""额外跑一次 image_00_center（seed=1000，与主实验相同），沿途截下几个中间画面，
用来说明“可见区域是按噪声档逐步加噪注入的”。结果存到 outputs/repaint/process/。
"""

import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

import repaint
import run_experiments as rx

OUT = rx.ROOT / "outputs" / "repaint" / "process"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    env = rx.load_notebook_environment()
    device = env["DEVICE"]
    steps = rx.STEPS
    schedule = env["make_schedule"](steps, device)

    reference = rx.load_gen_reference(0)
    known_mask = rx.make_known_mask("center")
    observed = rx.make_observed(reference, known_mask)

    # 选几个档位：一开始完全是噪声；中段人脸轮廓出现；最后完全干净。
    levels = [249, 200, 150, 100, 50, 10, 0]
    capture = {i: None for i in levels}
    started = time.perf_counter()
    prediction = repaint.repaint(
        env["model"], observed, known_mask, schedule, seed=1000, device=device,
        jump_length=rx.DEFAULT_JUMP_LENGTH, jump_n_sample=1, capture=capture,
    )
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    for i, image in capture.items():
        Image.fromarray(image).save(OUT / f"step_{i:03d}.png")
    Image.fromarray(prediction).save(OUT / "final.png")
    (OUT / "meta.json").write_text(json.dumps({
        "case": "image_00_center", "seed": 1000, "steps": steps, "levels": levels,
        "elapsed_sec": round(elapsed, 2),
        "note": "levels 是采样日程下标，对应原始训练时间步 times[i]；249 最吵，0 最干净",
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print("saved", OUT, "elapsed", round(elapsed, 2), "s")


if __name__ == "__main__":
    main()
