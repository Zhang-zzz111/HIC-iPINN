# -*- coding: utf-8 -*-
from __future__ import annotations

from pathlib import Path as _PaperPath
_PAPER_ROOT = _PaperPath(__file__).resolve().parents[5]


import os
import math
import importlib.util
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt


# ============================================================
# User paths: modify these four if needed
# ============================================================
MAIN_SCRIPT_PATH = str(_PAPER_ROOT / 'outputs/PINN/Components/Soft-IC/rise/physical_checks')
TRANSIENT_CKPT_PATH = str(_PAPER_ROOT / 'outputs/PINN/Components/Soft-IC/rise/physical_checks')
STEADY_CKPT_OVERRIDE = str(_PAPER_ROOT / 'PINN/Steady/rise/steady.pt')
OUTDIR = str(_PAPER_ROOT / 'outputs/PINN/Components/Soft-IC/rise/physical_checks')


# ============================================================
# Diagnosis controls
# ============================================================
# Positive rise rates (m/d)
V_LIST = [0.8,1.1, 2.7, 3.5, 4.5, 4.7]
FRACS = [0.12, 0.25, 0.50, 0.62, 0.75, 0.88, 1.00]
FORCE_ENDPOINT_RATE = 4.5
FORCE_ENDPOINT_DAY = 7.0

NX_BED = 401
NZ_LEFT = 301
LEFT_WINDOW_XMAX = 50.0
CLAMP_QN_ABS = None  # e.g. 50.0 if you want display-only clipping
SAVE_PROFILE_FOR_EACH_CASE = True

# 输出精简控制
PRINT_PER_TIME_ROWS = True          # 逐时刻仍打印，但只保留关键指标
PRINT_KEY_SUMMARY = True            # 每个工况打印 1 行关键摘要
SAVE_RANKING_TABLES = True          # 仍保存 csv 排名表，终端不展开大段表格
SAVE_HEATMAPS = True                # 仍保存少量热力图

plt.rcParams["axes.unicode_minus"] = False


# ============================================================
# Helpers
# ============================================================
def _load_module(module_path: str):
    print("[INFO] 导入主程序 ...")
    spec = importlib.util.spec_from_file_location("pinn_src", module_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import main script: {module_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _infer_mlp_shape_from_state_dict(state: Dict[str, torch.Tensor]) -> Tuple[int, int]:
    linear_w = [(k, v) for k, v in state.items() if k.endswith(".weight") and torch.is_tensor(v) and v.ndim == 2]
    if not linear_w:
        raise RuntimeError("Cannot infer network shape from checkpoint.")
    linear_w.sort(key=lambda kv: kv[0])
    width = int(linear_w[0][1].shape[0])
    depth = len(linear_w)
    return width, depth


def _load_transient_model(mod, ckpt_path: str, device: torch.device):
    raw = torch.load(ckpt_path, map_location=device)
    if isinstance(raw, torch.nn.Module):
        model = raw.to(device)
        model.eval()
        print(f"[INFO] Transient checkpoint loaded as nn.Module: {ckpt_path}")
        return model

    if isinstance(raw, dict):
        state = raw.get("model_state", raw.get("state_dict", raw))
    else:
        state = raw

    if not isinstance(state, dict):
        raise RuntimeError("Unsupported checkpoint format.")

    width, depth = _infer_mlp_shape_from_state_dict(state)
    t0 = 0.0
    t1 = float(getattr(mod, "T_MAX", 30.0))
    if hasattr(mod, "PINN_SpaceTime"):
        model = mod.PINN_SpaceTime(width=width, depth=depth, t0=t0, t1=t1).to(device)
    else:
        raise RuntimeError("Main script has no PINN_SpaceTime class.")

    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing:
        print(f"[WARN] Missing keys when loading transient model: {missing[:8]}{'...' if len(missing) > 8 else ''}")
    if unexpected:
        print(f"[WARN] Unexpected keys when loading transient model: {unexpected[:8]}{'...' if len(unexpected) > 8 else ''}")

    model.eval()
    print(f"[INFO] Transient checkpoint loaded: {ckpt_path}")
    return model


def _override_steady_if_needed(mod, override_path: Optional[str], device: torch.device):
    if not override_path:
        return
    if not os.path.exists(override_path):
        print(f"[WARN] Override steady checkpoint not found: {override_path}")
        return
    if not hasattr(mod, "STEADY_IC_MODEL"):
        print("[WARN] Main script has no STEADY_IC_MODEL; skip override.")
        return

    ckpt = torch.load(override_path, map_location=device)
    state = ckpt.get("model_state", ckpt.get("state_dict", ckpt)) if isinstance(ckpt, dict) else ckpt
    try:
        mod.STEADY_IC_MODEL.load_state_dict(state, strict=False)
        mod.STEADY_IC_MODEL.eval()
        for p in mod.STEADY_IC_MODEL.parameters():
            p.requires_grad_(False)
        print(f"[INFO] Override steady checkpoint loaded: {override_path}")
    except Exception as e:
        print(f"[WARN] Failed to override steady checkpoint: {e}")


def _tend_of_v(mod, v_val: float) -> float:
    if hasattr(mod, "Tend_of_v"):
        v = torch.tensor([[float(v_val)]], dtype=torch.float32, device=mod.device if hasattr(mod, "device") else "cpu")
        out = mod.Tend_of_v(v)
        return float(out.detach().cpu().reshape(-1)[0])
    h_start = float(getattr(mod, "H_START"))
    h_target = float(getattr(mod, "H_TARGET"))
    return abs(h_target - h_start) / max(abs(float(v_val)), 1e-12)


def _eval_time_for_frac(v_val: float, frac: float, t_end: float) -> float:
    if (
        abs(abs(float(v_val)) - float(FORCE_ENDPOINT_RATE)) <= 1e-9
        and abs(float(frac) - 1.0) <= 1e-9
    ):
        return float(FORCE_ENDPOINT_DAY)
    return float(frac) * float(t_end)


def _bed_unit_normal(mod, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    dzdx = mod.bed_dzdx_fn(x)
    nx = dzdx
    nz = -torch.ones_like(dzdx)
    norm = torch.sqrt(nx * nx + nz * nz + 1e-12)
    return nx / norm, nz / norm


def _left_outward_qn(mod, model, x: torch.Tensor, z: torch.Tensor, t: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    psi = model(x, z, t, v)
    psi_x = torch.autograd.grad(psi.sum(), x, retain_graph=True, create_graph=False)[0]
    K = mod.K_from_table(psi)
    # outward normal at left boundary is (-1, 0), so q·n = K * psi_x
    qn = K * psi_x
    return qn


def _h_n_from_psi(mod, psi: torch.Tensor, x: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    psi_x = torch.autograd.grad(psi.sum(), x, retain_graph=True, create_graph=False)[0]
    psi_z = torch.autograd.grad(psi.sum(), z, retain_graph=True, create_graph=False)[0]
    nx, nz = _bed_unit_normal(mod, x)
    h_n = psi_x * nx + (psi_z + 1.0) * nz
    return h_n


def diagnose_bed_profile(mod, model, *, t_eval: float, v_val: float, nx: int = 401) -> Dict[str, np.ndarray]:
    device = mod.device if hasattr(mod, "device") else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x = torch.linspace(0.0, float(getattr(mod, "DOMAIN_L")), int(nx), device=device, dtype=torch.float32).view(-1, 1)
    z = mod.z_bed(x)
    t = torch.full_like(x, float(t_eval))
    v = torch.full_like(x, float(v_val))

    x = x.detach().requires_grad_(True)
    z = z.detach().requires_grad_(True)
    t = t.detach().requires_grad_(True)
    v = v.detach().requires_grad_(True)

    with torch.enable_grad():
        psi_total = model(x, z, t, v)
        psi_base = mod.STEADY_IC_MODEL(x, z)
        psi_corr = psi_total - psi_base

        h_n_total = _h_n_from_psi(mod, psi_total, x, z)
        h_n_base = _h_n_from_psi(mod, psi_base, x, z)
        h_n_corr = _h_n_from_psi(mod, psi_corr, x, z)

        K = mod.K_from_table(psi_total)
        qn = -K * h_n_total

    x_np = x.detach().cpu().numpy().reshape(-1)
    psi_np = psi_total.detach().cpu().numpy().reshape(-1)
    qn_np = qn.detach().cpu().numpy().reshape(-1)
    hn_total_np = h_n_total.detach().cpu().numpy().reshape(-1)
    hn_base_np = h_n_base.detach().cpu().numpy().reshape(-1)
    hn_corr_np = h_n_corr.detach().cpu().numpy().reshape(-1)
    K_np = K.detach().cpu().numpy().reshape(-1)

    if CLAMP_QN_ABS is not None:
        qn_np = np.clip(qn_np, -float(CLAMP_QN_ABS), float(CLAMP_QN_ABS))

    abs_qn = np.abs(qn_np)
    idx_max_abs = int(np.argmax(abs_qn))
    idx_min = int(np.argmin(qn_np))
    idx_max = int(np.argmax(qn_np))

    left_mask = x_np <= float(LEFT_WINDOW_XMAX)
    left_share = float(abs_qn[left_mask].mean() / max(abs_qn.mean(), 1e-12)) if np.any(left_mask) else np.nan

    qn_pos = np.clip(qn_np, 0.0, None)
    qn_neg_abs = np.clip(-qn_np, 0.0, None)

    out = {
        "x": x_np,
        "psi": psi_np,
        "K": K_np,
        "qbed": qn_np,
        "hn_total": hn_total_np,
        "hn_base": hn_base_np,
        "hn_corr": hn_corr_np,
        "qbed_signed_mean": float(qn_np.mean()),
        "qbed_mean_abs": float(abs_qn.mean()),
        "qbed_max_abs": float(abs_qn[idx_max_abs]),
        "qbed_x_at_max_abs": float(x_np[idx_max_abs]),
        "qbed_at_max_abs": float(qn_np[idx_max_abs]),
        "qbed_pos_mean": float(qn_pos.mean()),
        "qbed_neg_mean_abs": float(qn_neg_abs.mean()),
        "qbed_pos_frac_points": float(np.mean(qn_np > 0.0)),
        "qbed_neg_frac_points": float(np.mean(qn_np < 0.0)),
        "qbed_x_at_min": float(x_np[idx_min]),
        "qbed_min": float(qn_np[idx_min]),
        "qbed_x_at_max": float(x_np[idx_max]),
        "qbed_max": float(qn_np[idx_max]),
        "bed_left_window_share_abs": left_share,
        "bed_hn_total_mean_abs": float(np.mean(np.abs(hn_total_np))),
        "bed_hn_base_mean_abs": float(np.mean(np.abs(hn_base_np))),
        "bed_hn_corr_mean_abs": float(np.mean(np.abs(hn_corr_np))),
        "corr_over_base_hn_ratio": float(np.mean(np.abs(hn_corr_np)) / max(np.mean(np.abs(hn_base_np)), 1e-12)),
    }
    return out


def diagnose_left_flux(mod, model, *, t_eval: float, v_val: float, nz: int = 301) -> Dict[str, float]:
    device = mod.device if hasattr(mod, "device") else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x = torch.zeros((int(nz), 1), device=device, dtype=torch.float32)
    zb = mod.z_bed(x)
    zt = mod.z_top(x)
    z = torch.linspace(float(zb[0].item()), float(zt[0].item()), int(nz), device=device, dtype=torch.float32).view(-1, 1)
    t = torch.full_like(z, float(t_eval))
    v = torch.full_like(z, float(v_val))

    x = x.detach().requires_grad_(True)
    z = z.detach().requires_grad_(True)
    t = t.detach().requires_grad_(True)
    v = v.detach().requires_grad_(True)

    with torch.enable_grad():
        qn_left = _left_outward_qn(mod, model, x, z, t, v)

    qn_np = qn_left.detach().cpu().numpy().reshape(-1)
    return {
        "left_qn_signed_mean": float(np.mean(qn_np)),
        "left_qn_mean_abs": float(np.mean(np.abs(qn_np))),
        "left_qn_pos_mean": float(np.mean(np.clip(qn_np, 0.0, None))),
        "left_qn_neg_mean_abs": float(np.mean(np.clip(-qn_np, 0.0, None))),
    }


def _save_case_profile(outdir: Path, v_val: float, frac: float, t_eval: float, prof: Dict[str, np.ndarray]) -> None:
    prof_dir = outdir / "profiles"
    prof_dir.mkdir(parents=True, exist_ok=True)

    base = f"v{v_val:.3f}_frac{frac:.2f}_t{t_eval:.3f}".replace("-", "m").replace(".", "p")
    csv_path = prof_dir / f"{base}.csv"
    fig_path = prof_dir / f"{base}.png"

    df = pd.DataFrame({
        "x": prof["x"],
        "psi": prof["psi"],
        "K": prof["K"],
        "qbed": prof["qbed"],
        "hn_total": prof["hn_total"],
        "hn_base": prof["hn_base"],
        "hn_corr": prof["hn_corr"],
    })
    df.to_csv(csv_path, index=False, encoding="utf-8-sig")

    fig = plt.figure(figsize=(8.2, 4.8))
    ax = fig.add_subplot(111)
    ax.plot(prof["x"], prof["qbed"], linewidth=1.6)
    ax.axhline(0.0, linewidth=1.0, linestyle="--")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("q_n on bed")
    ax.set_title(f"Rise bed profile | v={v_val:.3f} m/d | frac={frac:.2f} | t={t_eval:.3f} d")
    fig.tight_layout()
    fig.savefig(fig_path, dpi=180)
    plt.close(fig)


def _make_heatmap(outdir: Path, df: pd.DataFrame, value_col: str, title: str, filename: str) -> None:
    fig_dir = outdir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    pivot = df.pivot(index="v", columns="frac", values=value_col).sort_index()
    if pivot.empty:
        return

    fig = plt.figure(figsize=(7.6, 4.6))
    ax = fig.add_subplot(111)
    im = ax.imshow(pivot.to_numpy(), aspect="auto", origin="lower")
    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels([f"{c:.2f}" for c in pivot.columns], rotation=0)
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels([f"{r:.2f}" for r in pivot.index])
    ax.set_xlabel("t / T_end")
    ax.set_ylabel("v (m/d)")
    ax.set_title(title)
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(fig_dir / filename, dpi=180)
    plt.close(fig)




def _build_scenario_summary(df: pd.DataFrame) -> pd.DataFrame:
    rows: List[Dict[str, float]] = []
    if df.empty:
        return pd.DataFrame(rows)

    for v_val, sub in df.groupby("v", sort=True):
        sub = sub.sort_values("t_eval").reset_index(drop=True)
        worst_abs_row = sub.loc[sub["qbed_mean_abs"].idxmax()]
        end_row = sub.iloc[-1]
        left_row = sub.loc[sub["bed_left_window_share_abs"].idxmax()]

        rows.append({
            "v": float(v_val),
            "worst_qbed_mean_abs": float(worst_abs_row["qbed_mean_abs"]),
            "worst_frac": float(worst_abs_row["frac"]),
            "worst_t_eval": float(worst_abs_row["t_eval"]),
            "worst_x_at_max_abs": float(worst_abs_row["qbed_x_at_max_abs"]),
            "end_qbed_mean_abs": float(end_row["qbed_mean_abs"]),
            "end_qbed_signed_mean": float(end_row["qbed_signed_mean"]),
            "end_left_qn_mean_abs": float(end_row["left_qn_mean_abs"]),
            "max_bed_left50_share": float(left_row["bed_left_window_share_abs"]),
            "left50_frac_at_max": float(left_row["frac"]),
            "left50_t_eval_at_max": float(left_row["t_eval"]),
        })
    return pd.DataFrame(rows).sort_values("v").reset_index(drop=True)


def _print_key_bed_metrics(df_scen: pd.DataFrame) -> None:
    if df_scen.empty:
        return
    print("\n[KEY BED METRICS] 建议优先看这一段：")
    for _, row in df_scen.iterrows():
        print(
            f"|v|={row['v']:.3f} m/d | "
            f"worst_abs={row['worst_qbed_mean_abs']:.3e} @ frac{row['worst_frac']:.2f} "
            f"(t={row['worst_t_eval']:.3f} d) | "
            f"worst_x={row['worst_x_at_max_abs']:.1f} m | "
            f"end_abs={row['end_qbed_mean_abs']:.3e} | "
            f"end_signed={row['end_qbed_signed_mean']:+.3e} | "
            f"max_left50={row['max_bed_left50_share']:.2f} "
            f"@ frac{row['left50_frac_at_max']:.2f} | "
            f"end_left_qabs={row['end_left_qn_mean_abs']:.3e}"
        )

def main():
    outdir = Path(OUTDIR)
    outdir.mkdir(parents=True, exist_ok=True)

    mod = _load_module(MAIN_SCRIPT_PATH)
    device = mod.device if hasattr(mod, "device") else torch.device("cuda" if torch.cuda.is_available() else "cpu")

    _override_steady_if_needed(mod, STEADY_CKPT_OVERRIDE, device)
    model = _load_transient_model(mod, TRANSIENT_CKPT_PATH, device)

    rows: List[Dict[str, float]] = []

    for v_val in V_LIST:
        t_end = _tend_of_v(mod, float(v_val))
        print(f"\n[CASE] v={v_val:.3f} m/d | T_end={t_end:.3f} d")
        for frac in FRACS:
            t_eval = _eval_time_for_frac(v_val, frac, t_end)

            bed = diagnose_bed_profile(mod, model, t_eval=t_eval, v_val=float(v_val), nx=NX_BED)
            left = diagnose_left_flux(mod, model, t_eval=t_eval, v_val=float(v_val), nz=NZ_LEFT)

            row = {
                "v": float(v_val),
                "frac": float(frac),
                "t_eval": float(t_eval),
                **{k: v for k, v in bed.items() if not isinstance(v, np.ndarray)},
                **left,
            }
            rows.append(row)

            if PRINT_PER_TIME_ROWS:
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

            if SAVE_PROFILE_FOR_EACH_CASE:
                _save_case_profile(outdir, float(v_val), float(frac), float(t_eval), bed)

    df = pd.DataFrame(rows).sort_values(["v", "t_eval"]).reset_index(drop=True)
    summary_path = outdir / "rise_bed_issue_summary.csv"
    df.to_csv(summary_path, index=False, encoding="utf-8-sig")
    print(f"\n[OK] Summary saved: {summary_path}")

    scen = _build_scenario_summary(df)
    scen_path = outdir / "rise_bed_issue_scenario_summary.csv"
    scen.to_csv(scen_path, index=False, encoding="utf-8-sig")
    print(f"[OK] Scenario summary saved: {scen_path}")

    if SAVE_RANKING_TABLES:
        worst_abs = df.sort_values("qbed_mean_abs", ascending=False).head(12)
        worst_abs.to_csv(outdir / "ranking_by_qbed_mean_abs.csv", index=False, encoding="utf-8-sig")

    if SAVE_HEATMAPS:
        _make_heatmap(outdir, df, "qbed_mean_abs", "Rise bed | mean abs(q_n)", "heatmap_qbed_mean_abs.png")
        _make_heatmap(outdir, df, "qbed_signed_mean", "Rise bed | signed mean(q_n)", "heatmap_qbed_signed_mean.png")
        _make_heatmap(outdir, df, "bed_left_window_share_abs", "Rise bed | left-50m share", "heatmap_bed_left50_share.png")

    if PRINT_KEY_SUMMARY:
        _print_key_bed_metrics(scen)

    print("\n[DONE]")

if __name__ == "__main__":
    main()
