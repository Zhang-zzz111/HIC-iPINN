
from pathlib import Path as _PaperPath
_PAPER_ROOT = _PaperPath(__file__).resolve().parents[4]

import importlib.util
import os
import torch
import numpy as np


ORIG_SCRIPT = str(_PAPER_ROOT / 'outputs/PINN/HIC-iPINN/rise/physical_checks')


def load_orig():
    spec = importlib.util.spec_from_file_location("orig_rise_pde", ORIG_SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def build_compute_with_override(mod):
    def frac_to_integer_day_override(frac: float, t_end: float, v_val: float):
        if abs(abs(float(v_val)) - 4.5) < 1e-9 and abs(float(frac) - 1.0) < 1e-12:
            return 7, 7.0
        raw = float(frac) * float(t_end)
        day_int = int(round(raw))
        day_int = max(1, day_int)
        day_max = max(1, int(np.ceil(float(t_end))))
        day_int = min(day_int, day_max)
        return day_int, float(day_int)

    def compute_region_matrices(model):
        nv = len(mod.V_LIST)
        nt = len(mod.T_FRACS)
        mats = {
            "global_mean": np.full((nv, nt), np.nan),
            "global_p95": np.full((nv, nt), np.nan),
            "global_max": np.full((nv, nt), np.nan),
            "front_mean": np.full((nv, nt), np.nan),
            "front_p95": np.full((nv, nt), np.nan),
            "front_max": np.full((nv, nt), np.nan),
            "dry1_mean": np.full((nv, nt), np.nan),
            "dry1_p95": np.full((nv, nt), np.nan),
            "dry1_max": np.full((nv, nt), np.nan),
            "dry2_mean": np.full((nv, nt), np.nan),
            "dry2_p95": np.full((nv, nt), np.nan),
            "dry2_max": np.full((nv, nt), np.nan),
            "t_day_int": np.full((nv, nt), np.nan),
        }

        total = nv * nt
        done = 0
        print("Computing regional PDE matrices (4.5 endpoint forced to Day 7)...")

        for i, v_val in enumerate(mod.V_LIST):
            v_t = torch.tensor([[v_val]], dtype=torch.float32, device=mod.device)
            t_end = float(mod.Tend_of_v(v_t).item())

            for j, frac in enumerate(mod.T_FRACS):
                day_int, t_val = frac_to_integer_day_override(frac, t_end, v_val)

                gm, gp, gx = mod.eval_pde_global(model, v_val, t_val, n=mod.N_GLOBAL)
                fm, fp, fx = mod.eval_pde_front(model, v_val, t_val, n=mod.N_FRONT, x_max=mod.X_FRONT_MAX)
                d1m, d1p, d1x = mod.eval_pde_dry_band(
                    model, v_val, t_val, n=mod.N_DRY1, x_max=mod.X_DRY_MAX,
                    dz_low=mod.DRY1_DZ_LOW, dz_high=mod.DRY1_DZ_HIGH
                )
                d2m, d2p, d2x = mod.eval_pde_dry_band(
                    model, v_val, t_val, n=mod.N_DRY2, x_max=mod.X_DRY_MAX,
                    dz_low=mod.DRY2_DZ_LOW, dz_high=mod.DRY2_DZ_HIGH
                )

                mats["global_mean"][i, j], mats["global_p95"][i, j], mats["global_max"][i, j] = gm, gp, gx
                mats["front_mean"][i, j], mats["front_p95"][i, j], mats["front_max"][i, j] = fm, fp, fx
                mats["dry1_mean"][i, j], mats["dry1_p95"][i, j], mats["dry1_max"][i, j] = d1m, d1p, d1x
                mats["dry2_mean"][i, j], mats["dry2_p95"][i, j], mats["dry2_max"][i, j] = d2m, d2p, d2x
                mats["t_day_int"][i, j] = day_int

                done += 1
                print(
                    f"[{done:>2d}/{total}] v={v_val:.1f} t/T={frac:.0%} day={day_int:>2d} | "
                    f"global={gm:.3e} front={fm:.3e} dry1={d1m:.3e} dry2={d2m:.3e}"
                )

        return mats

    return compute_region_matrices


def main():
    mod = load_orig()
    mod.OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "pde_detect_4p5_day7")
    os.makedirs(mod.OUTPUT_DIR, exist_ok=True)
    mod.compute_region_matrices = build_compute_with_override(mod)

    model = mod.load_model(mod.BEST_CKPT)
    mats = mod.compute_region_matrices(model)
    mod.plot_mean_heatmap(mats)
    mod.plot_p95_heatmap(mats)
    mod.plot_region_curves(mats)
    mod.save_csv(mats)
    mod.print_summary(mats)
    print(f"\n[DONE] Outputs saved to: {mod.OUTPUT_DIR}")


if __name__ == "__main__":
    main()
