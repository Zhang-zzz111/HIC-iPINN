from __future__ import annotations

from pathlib import Path as _PaperPath
_PAPER_ROOT = _PaperPath(__file__).resolve().parents[4]


import importlib.util
import os
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import torch


ORIGINAL_NAME = "rise_bed_issue_minimal.py"
OUTPUT_SUBDIR = "rise_bed_issue_output_4p5day7"
TARGET_RATE = 4.5
TARGET_DAY = 7.0


def _load_original():
    here = os.path.dirname(__file__)
    src = os.path.join(here, ORIGINAL_NAME)
    if not os.path.exists(src):
        raise FileNotFoundError(f"Original script not found: {src}")
    spec = importlib.util.spec_from_file_location("rise_bed_issue_src", src)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import original script: {src}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    mod = _load_original()
    outdir = Path(os.path.join(os.path.dirname(__file__), OUTPUT_SUBDIR))
    outdir.mkdir(parents=True, exist_ok=True)

    device = mod.mod.device if hasattr(mod, "mod") else None
    # Follow original initialization path exactly.
    main_mod = mod._load_module(mod.MAIN_SCRIPT_PATH)
    device = main_mod.device if hasattr(main_mod, "device") else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mod._override_steady_if_needed(main_mod, mod.STEADY_CKPT_OVERRIDE, device)
    model = mod._load_transient_model(main_mod, mod.TRANSIENT_CKPT_PATH, device)

    rows: List[Dict[str, float]] = []

    for v_val in mod.V_LIST:
        t_end = mod._tend_of_v(main_mod, float(v_val))
        print(f"\n[CASE] v={v_val:.3f} m/d | T_end={t_end:.3f} d")
        for frac in mod.FRACS:
            t_eval = float(frac) * float(t_end)
            if abs(abs(float(v_val)) - TARGET_RATE) <= 1e-9 and abs(float(frac) - 1.0) <= 1e-9:
                t_eval = float(TARGET_DAY)

            bed = mod.diagnose_bed_profile(main_mod, model, t_eval=t_eval, v_val=float(v_val), nx=mod.NX_BED)
            left = mod.diagnose_left_flux(main_mod, model, t_eval=t_eval, v_val=float(v_val), nz=mod.NZ_LEFT)

            row = {
                "v": float(v_val),
                "frac": float(frac),
                "t_eval": float(t_eval),
                **{k: v for k, v in bed.items() if not isinstance(v, np.ndarray)},
                **left,
            }
            rows.append(row)

            if mod.PRINT_PER_TIME_ROWS:
                print(
                    f"  frac={frac:>4.2f} t={t_eval:>6.3f} | "
                    f"qabs={row['qbed_mean_abs']:.3e} | "
                    f"qsign={row['qbed_signed_mean']:+.3e} | "
                    f"q+={row['qbed_pos_mean']:.3e} | "
                    f"q-={row['qbed_neg_mean_abs']:.3e} | "
                    f"x_worst={row['qbed_x_at_max_abs']:.1f} m | "
                    f"left50={row['bed_left_window_share_abs']:.2f} | "
                    f"left_qabs={row['left_qn_mean_abs']:.3e}"
                )

            if mod.SAVE_PROFILE_FOR_EACH_CASE:
                mod._save_case_profile(outdir, float(v_val), float(frac), float(t_eval), bed)

    df = pd.DataFrame(rows).sort_values(["v", "t_eval"]).reset_index(drop=True)
    summary_path = outdir / "rise_bed_issue_summary.csv"
    df.to_csv(summary_path, index=False, encoding="utf-8-sig")
    print(f"\n[OK] Summary saved: {summary_path}")

    scen = mod._build_scenario_summary(df)
    scen_path = outdir / "rise_bed_issue_scenario_summary.csv"
    scen.to_csv(scen_path, index=False, encoding="utf-8-sig")
    print(f"[OK] Scenario summary saved: {scen_path}")

    if mod.SAVE_RANKING_TABLES:
        worst_abs = df.sort_values("qbed_mean_abs", ascending=False).head(12)
        worst_abs.to_csv(outdir / "ranking_by_qbed_mean_abs.csv", index=False, encoding="utf-8-sig")

    if mod.SAVE_HEATMAPS:
        mod._make_heatmap(outdir, df, "qbed_mean_abs", "Rise bed | mean abs(q_n)", "heatmap_qbed_mean_abs.png")
        mod._make_heatmap(outdir, df, "qbed_signed_mean", "Rise bed | signed mean(q_n)", "heatmap_qbed_signed_mean.png")
        mod._make_heatmap(outdir, df, "bed_left_window_share_abs", "Rise bed | left-50m share", "heatmap_bed_left50_share.png")

    if mod.PRINT_KEY_SUMMARY:
        mod._print_key_bed_metrics(scen)

    print("\n[DONE]")


if __name__ == "__main__":
    main()
