from __future__ import annotations

from pathlib import Path as _PaperPath
_PAPER_ROOT = _PaperPath(__file__).resolve().parents[4]


import importlib.util
import os

import numpy as np
import torch


ORIGINAL_NAME = "修改vgpinn边界条件验证.py"
OUTPUT_SUBDIR = "左边界条件验证_4p5day7"
TARGET_RATE = 4.5
TARGET_DAY = 7


def _load_original():
    here = os.path.dirname(__file__)
    src = os.path.join(here, ORIGINAL_NAME)
    if not os.path.exists(src):
        raise FileNotFoundError(f"Original script not found: {src}")
    spec = importlib.util.spec_from_file_location("left_boundary_up_src", src)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import original script: {src}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _patched_compute_boundary_matrices(mod, model):
    nv = len(mod.V_LIST)
    nt = len(mod.T_FRACS)
    mean_mats = {k: np.full((nv, nt), np.nan) for k in mod.METRIC_KEYS}
    p95_mats = {k: np.full((nv, nt), np.nan) for k in mod.METRIC_KEYS}
    max_mats = {k: np.full((nv, nt), np.nan) for k in mod.METRIC_KEYS}
    t_day_int = np.full((nv, nt), np.nan)

    total = nv * nt
    done = 0
    print("开始计算：左边界 4 指标（整数天评估，4.5 终点强制 Day 7）...")

    for i, v_val in enumerate(mod.V_LIST):
        v_t = torch.tensor([[v_val]], dtype=torch.float32, device=mod.device)
        t_end = float(mod.Tend_of_v(v_t).item())

        for j, frac in enumerate(mod.T_FRACS):
            day_int, t_val = mod.frac_to_integer_day(frac, t_end)
            if abs(abs(float(v_val)) - TARGET_RATE) <= 1e-9 and abs(float(frac) - 1.0) <= 1e-9:
                day_int, t_val = int(TARGET_DAY), float(TARGET_DAY)
            t_day_int[i, j] = day_int

            s1 = mod.eval_left_submerged_dirichlet(model, v_val, t_val)
            s2 = mod.eval_left_exposed_pressure_violation(model, v_val, t_val)
            s3 = mod.eval_left_exposed_inflow_violation(model, v_val, t_val)
            s4 = mod.eval_left_exposed_flux_mag(model, v_val, t_val)

            stats = {
                "sub_dirichlet": s1,
                "exp_pos": s2,
                "exp_inflow": s3,
                "exp_fluxmag": s4,
            }
            for key, (m, p, mx) in stats.items():
                mean_mats[key][i, j] = m
                p95_mats[key][i, j] = p
                max_mats[key][i, j] = mx

            done += 1
            print(
                f"[{done:>2d}/{total}] v={v_val:.1f} t/T={frac:.0%} day={day_int:>2d} | "
                f"sub={s1[0]:.3e} pos={s2[0]:.3e} inflow={s3[0]:.3e} flux={s4[0]:.3e}"
            )

    return mean_mats, p95_mats, max_mats, t_day_int


def main():
    mod = _load_original()
    mod.OUTPUT_DIR = os.path.join(os.path.dirname(__file__), OUTPUT_SUBDIR)
    os.makedirs(mod.OUTPUT_DIR, exist_ok=True)
    model = mod.load_model(mod.BEST_CKPT)
    mean_mats, p95_mats, max_mats, t_day_int = _patched_compute_boundary_matrices(mod, model)
    mod._plot_metric_grid(
        mean_mats,
        title="左边界 4 指标热力图（mean，整数天评估，4.5终点=Day7）",
        save_path=os.path.join(mod.OUTPUT_DIR, "left_boundary_mean_heatmap_integer_day.png"),
    )
    mod._plot_metric_grid(
        p95_mats,
        title="左边界 4 指标热力图（p95，整数天评估，4.5终点=Day7）",
        save_path=os.path.join(mod.OUTPUT_DIR, "left_boundary_p95_heatmap_integer_day.png"),
    )
    mod.save_csv(mean_mats, p95_mats, max_mats, t_day_int, os.path.join(mod.OUTPUT_DIR, "left_boundary_summary_integer_day.csv"))
    mod.print_summary(mean_mats, t_day_int)
    print(f"\n[DONE] 所有结果已保存到: {mod.OUTPUT_DIR}")


if __name__ == "__main__":
    main()
