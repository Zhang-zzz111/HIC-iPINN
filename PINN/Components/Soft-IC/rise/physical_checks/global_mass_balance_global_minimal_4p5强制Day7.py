
# -*- coding: utf-8 -*-
"""
独立的坡体整体质量守恒检测脚本（针对参数化瞬态 PINN，上升工况版）

目的：
1) 不改训练主程序，只复用主程序中的模型、几何、K(psi)、M(psi)、质量守恒定义；
2) 对每个工况 v、每个评估时刻 t，计算积分形式的整体质量守恒：
      ∫Ω M(psi) psi_t dΩ + ∫∂Ω q·n dΓ = 0
3) 输出 Sdot / Qleft / Qright / Qtop / Qbed / MB_residual / MB_int；
4) 给出各项绝对值占比，帮助判断“不守恒主要是谁造成的”；
5) 在保留“瞬时检查”的同时，新增“全时段累计守恒”汇总，避免被单个最坏时刻一票否决：
      E_signed = |∫ R(t) dt| / ∫ sum_abs_terms(t) dt
      E_abs    =  ∫ |R(t)| dt / ∫ sum_abs_terms(t) dt
   其中 R(t) = Sdot + Qleft + Qright + Qtop + Qbed

你需要至少修改：
- SOURCE_SCRIPT_PATH
- BEST_CKPT_PATH
- OUT_DIR
可选：
- STEADY_CKPT_OVERRIDE
"""
from __future__ import annotations

from pathlib import Path as _PaperPath
_PAPER_ROOT = _PaperPath(__file__).resolve().parents[5]


import os
import math
import importlib.util
import warnings
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt

# Suppress matplotlib glyph warnings if any non-ASCII text remains.
warnings.filterwarnings(
    'ignore',
    message=r'Glyph .* missing from font',
    category=UserWarning,
)

# NumPy 2.x 中 np.trapz 已弃用；优先使用 np.trapezoid，兼容旧版本则回退到 np.trapz。
_NP_TRAPEZOID = np.trapezoid if hasattr(np, "trapezoid") else np.trapz

# =============================================================================
# 1) 配置区
# =============================================================================
SOURCE_SCRIPT_PATH = str(_PAPER_ROOT / 'outputs/PINN/Components/Soft-IC/rise/physical_checks')
BEST_CKPT_PATH = str(_PAPER_ROOT / 'outputs/PINN/Components/Soft-IC/rise/physical_checks')
STEADY_CKPT_OVERRIDE = str(_PAPER_ROOT / 'PINN/Steady/rise/steady.pt')
OUT_DIR = str(_PAPER_ROOT / 'outputs/PINN/Components/Soft-IC/rise/physical_checks')

# 上升工况（正号表示上升）
V_LIST = [0.8,1.1, 2.7, 3.5, 4.5, 4.7]

# 时间扫描模式
TIME_MODE = "fractions"   # "fractions" / "all_integer_days" / "custom_days"
T_FRACS = [0.12, 0.25, 0.50, 0.62, 0.75, 0.88, 1.00]
CUSTOM_DAYS = [0, 1, 3, 5, 8, 12, 16, 20, 24, 28, 30]

# Only the 4.5 m/d endpoint is aligned to the agreed Day-7 endpoint.
FORCE_ENDPOINT_RATE = 4.5
FORCE_ENDPOINT_DAY = 7.0

# 为了做“全时段累计守恒”，默认自动补上 t=0 与 t=T_end
FORCE_INCLUDE_T0 = True
FORCE_INCLUDE_TEND = True

# Monte-Carlo 积分参数（调用主程序已有 transient_mass_balance_integral）
MC_REPEATS = 5         # 重复次数；建议 3~10，越大越稳，越慢
MC_N_INT = 4096        # 域内点数
MC_N_BND = 1024        # 边界点数
MC_BASE_SEED = 2025

# 可选：顺便评估 PDE 残差代理（不是整体守恒主指标）
DO_MB_PROXY = False
PROXY_N = 4096

# 输出选项
SAVE_HEATMAPS = False
SAVE_SCENARIO_PLOTS = False
PRINT_WORST_ROWS = False
TOPK_WORST = 5

# ---- 输出精简开关 ----
PRINT_EACH_EVAL = False          # 是否打印每个评估时刻
PRINT_SCENARIO_SUMMARY = True    # 是否打印每个工况的一行摘要
IGNORE_T0_IN_CONSOLE = True      # 控制台摘要是否忽略 t0 对瞬时最差值的干扰

# =============================================================================
# 2) 工具函数
# =============================================================================

def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def extract_state_dict(ckpt_obj: Any) -> Dict[str, torch.Tensor]:
    if isinstance(ckpt_obj, dict):
        for key in ["model_state", "state_dict", "model", "net"]:
            if key in ckpt_obj and isinstance(ckpt_obj[key], dict):
                return ckpt_obj[key]
        if all(isinstance(k, str) for k in ckpt_obj.keys()):
            return ckpt_obj
    raise ValueError(f"无法从 checkpoint 中解析 state_dict，type={type(ckpt_obj)}")


def strip_module_prefix(state: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    if not state:
        return state
    has_module = all(k.startswith("module.") for k in state.keys())
    if not has_module:
        return state
    return {k[len("module."):]: v for k, v in state.items()}


def load_python_module_from_path(py_path: str, module_name: str = "pinn_src"):
    if not os.path.exists(py_path):
        raise FileNotFoundError(f"未找到主程序: {py_path}")
    spec = importlib.util.spec_from_file_location(module_name, py_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"无法导入主程序: {py_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_main_model(mod, best_ckpt_path: str):
    if not os.path.exists(best_ckpt_path):
        raise FileNotFoundError(f"未找到 best checkpoint: {best_ckpt_path}")

    model = mod.PINN_SpaceTime(
        width=128,
        depth=6,
        t0=0.0,
        t1=float(mod.T_MAX),
        g_mode='exp',
        g_tau=2.0,
        zero_init_last=True,
    ).to(mod.device)

    ck = torch.load(best_ckpt_path, map_location=mod.device)
    state = strip_module_prefix(extract_state_dict(ck))
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing or unexpected:
        print("[WARN] load_state_dict(strict=False) 信息如下：")
        if missing:
            print("       missing keys:", missing)
        if unexpected:
            print("       unexpected keys:", unexpected)
    model.eval()
    return model


def override_steady_ic_if_needed(mod, steady_ckpt_override: Optional[str]) -> None:
    if not steady_ckpt_override:
        return
    if not os.path.exists(steady_ckpt_override):
        raise FileNotFoundError(f"未找到初始场 checkpoint: {steady_ckpt_override}")
    ck = torch.load(steady_ckpt_override, map_location=mod.device)
    state = strip_module_prefix(extract_state_dict(ck))
    mod.STEADY_IC_MODEL.load_state_dict(state, strict=True)
    mod.STEADY_IC_MODEL.eval()
    for p in mod.STEADY_IC_MODEL.parameters():
        p.requires_grad = False
    print(f"[INFO] 已用 override 初始场模型替换主程序默认路径: {steady_ckpt_override}")


def seed_everything(seed: int) -> None:
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))


def _has_time(schedule: List[Dict[str, Any]], t_target: float, tol: float = 1e-10) -> bool:
    for item in schedule:
        if abs(float(item["t_eval"]) - float(t_target)) <= tol:
            return True
    return False


def _is_forced_endpoint(v_val: float, frac: float) -> bool:
    return (
        abs(abs(float(v_val)) - float(FORCE_ENDPOINT_RATE)) <= 1e-9
        and abs(float(frac) - 1.0) <= 1e-9
    )


def _effective_endpoint_time(v_val: float, tend: float) -> float:
    if abs(abs(float(v_val)) - float(FORCE_ENDPOINT_RATE)) <= 1e-9:
        return float(FORCE_ENDPOINT_DAY)
    return float(tend)


def _sort_schedule(schedule: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return sorted(schedule, key=lambda d: (float(d["t_eval"]), int(d["eval_index"])))


def get_eval_schedule_for_v(mod, v_val: float) -> List[Dict[str, Any]]:
    tend = float(mod.Tend_of_v(torch.tensor([[float(v_val)]], device=mod.device)).item())
    schedule: List[Dict[str, Any]] = []

    if TIME_MODE == "fractions":
        for i, frac in enumerate(T_FRACS):
            frac = float(frac)
            if 0.0 <= frac <= 1.0:
                t_eval = frac * tend
                eval_tag = f"frac{frac:.2f}"
                if _is_forced_endpoint(v_val, frac):
                    t_eval = float(FORCE_ENDPOINT_DAY)
                    eval_tag = f"{eval_tag}_day7"
                day_like = int(round(t_eval)) if abs(t_eval - round(t_eval)) < 1e-9 else np.nan
                schedule.append({
                    "eval_index": int(i),
                    "eval_type": "fraction",
                    "eval_tag": eval_tag,
                    "t_eval": float(t_eval),
                    "frac": float(frac),
                    "day_like": day_like,
                })
    else:
        max_day = int(math.floor(tend + 1e-12))
        if TIME_MODE == "all_integer_days":
            days = list(range(0, max_day + 1))
        elif TIME_MODE == "custom_days":
            days = [int(d) for d in CUSTOM_DAYS if 0 <= int(d) <= max_day]
        else:
            raise ValueError(f"未知 TIME_MODE: {TIME_MODE}")

        for i, day in enumerate(days):
            frac = float(day) / max(float(tend), 1e-12)
            schedule.append({
                "eval_index": int(i),
                "eval_type": "day",
                "eval_tag": f"day{int(day)}",
                "t_eval": float(day),
                "frac": float(frac),
                "day_like": int(day),
            })

    # 为全时段累计守恒补齐起点 / 终点
    if FORCE_INCLUDE_T0 and not _has_time(schedule, 0.0):
        schedule.append({
            "eval_index": -1,
            "eval_type": "endpoint",
            "eval_tag": "t0",
            "t_eval": 0.0,
            "frac": 0.0,
            "day_like": 0,
        })

    endpoint_t = _effective_endpoint_time(v_val, tend)
    if FORCE_INCLUDE_TEND and not _has_time(schedule, endpoint_t):
        next_idx = (max([int(s["eval_index"]) for s in schedule]) + 1) if schedule else 0
        day_like = int(round(endpoint_t)) if abs(endpoint_t - round(endpoint_t)) < 1e-9 else np.nan
        schedule.append({
            "eval_index": int(next_idx),
            "eval_type": "endpoint",
            "eval_tag": "tend_day7" if abs(float(endpoint_t) - float(tend)) > 1e-9 else "tend",
            "t_eval": float(endpoint_t),
            "frac": 1.0,
            "day_like": day_like,
        })

    return _sort_schedule(schedule)


def plot_heatmap(df: pd.DataFrame, value_col: str, out_png: str, title: str, cbar_label: str) -> None:
    if df.empty or value_col not in df.columns:
        return
    pivot = df.pivot_table(index="rate_md", columns="eval_index", values=value_col, aggfunc="mean")
    if pivot.empty:
        return

    data = pivot.to_numpy(dtype=float)
    masked = np.ma.masked_invalid(data)

    cmap = plt.get_cmap("viridis").copy()
    cmap.set_bad(color="white")

    fig, ax = plt.subplots(figsize=(12, 5.5), dpi=180)
    im = ax.imshow(masked, aspect="auto", interpolation="nearest", cmap=cmap)

    idx_to_tag = (
        df[["eval_index", "eval_tag"]]
        .drop_duplicates()
        .sort_values("eval_index")
    )
    xtags = [str(x) for x in idx_to_tag["eval_tag"].tolist()]

    ax.set_title(title)
    ax.set_xlabel("Evaluation point")
    ax.set_ylabel("|v| (m/d)")
    ax.set_xticks(np.arange(len(xtags)))
    ax.set_xticklabels(xtags, rotation=45, ha="right")
    ax.set_yticks(np.arange(len(pivot.index)))
    ax.set_yticklabels([f"{v:.1f}" for v in pivot.index.tolist()])

    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label(cbar_label)

    fig.tight_layout()
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] 热力图已保存: {out_png}")


def plot_scenario_curve(df_scen: pd.DataFrame, value_col: str, out_png: str, title: str, y_label: str) -> None:
    if df_scen.empty or value_col not in df_scen.columns:
        return
    use = df_scen.sort_values("rate_md")
    fig, ax = plt.subplots(figsize=(8.5, 4.8), dpi=180)
    ax.plot(use["rate_md"].to_numpy(dtype=float), use[value_col].to_numpy(dtype=float), marker="o")
    ax.set_title(title)
    ax.set_xlabel("|v| (m/d)")
    ax.set_ylabel(y_label)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] 工况汇总曲线已保存: {out_png}")


def transient_mass_balance_integral_local(mod, model, t_val, v_val, n_int=4096, n_bnd=1024, eps=1e-12):
    """本地积分形式质量守恒评估。

    当主程序没有提供 transient_mass_balance_integral(...) 时，
    使用与主程序口径一致的几何 / K(psi) / M(psi) / q 定义做本地回退。
    """
    L = float(mod.DOMAIN_L)
    z0 = float(mod.Z0_BED)
    ztop = float(mod.Z_TOP)
    m = float(mod.tan_theta)

    # ---------- 1) 域内储水变化项 ----------
    x = torch.rand(int(n_int), 1, device=mod.device, dtype=torch.float32) * L
    zb = mod.z_bed(x)
    h = ztop - zb
    z = zb + torch.rand_like(x) * h
    t = torch.full_like(x, float(t_val))
    v = torch.full_like(x, float(v_val))
    x, z, t, v = mod.make_leaf4(x, z, t, v, require_grad_v=False)

    psi = model(x, z, t, v)
    psi_t = torch.autograd.grad(psi.sum(), t, create_graph=False)[0]
    Mv = mod.vg_storage_M(psi)
    Sdot = L * torch.mean(h * (Mv * psi_t))

    # ---------- 2) 左边界 ----------
    zL = torch.linspace(z0, ztop, int(n_bnd), device=mod.device, dtype=torch.float32).view(-1, 1)
    xL = torch.zeros_like(zL)
    tL = torch.full_like(xL, float(t_val))
    vL = torch.full_like(xL, float(v_val))
    xL, zL, tL, vL = mod.make_leaf4(xL, zL, tL, vL, require_grad_v=False)
    psiL = model(xL, zL, tL, vL)
    psiL_x = torch.autograd.grad(psiL.sum(), xL, create_graph=False)[0]
    KL = mod.K_from_table(psiL)
    qxL = -KL * psiL_x
    Qleft = (ztop - z0) * torch.mean(-qxL)

    # ---------- 3) 右边界 ----------
    xR = torch.full((int(n_bnd), 1), L, device=mod.device, dtype=torch.float32)
    zR = torch.linspace(float(mod.z_bed(xR[:1]).item()), ztop, int(n_bnd), device=mod.device, dtype=torch.float32).view(-1, 1)
    tR = torch.full_like(xR, float(t_val))
    vR = torch.full_like(xR, float(v_val))
    xR, zR, tR, vR = mod.make_leaf4(xR, zR, tR, vR, require_grad_v=False)
    psiR = model(xR, zR, tR, vR)
    psiR_x = torch.autograd.grad(psiR.sum(), xR, create_graph=False)[0]
    KR = mod.K_from_table(psiR)
    qxR = -KR * psiR_x
    hR = float(ztop - float(mod.z_bed(xR[:1]).item()))
    Qright = hR * torch.mean(qxR)

    # ---------- 4) 顶边界 ----------
    xT = torch.rand(int(n_bnd), 1, device=mod.device, dtype=torch.float32) * L
    zT = torch.full_like(xT, ztop)
    tT = torch.full_like(xT, float(t_val))
    vT = torch.full_like(xT, float(v_val))
    xT, zT, tT, vT = mod.make_leaf4(xT, zT, tT, vT, require_grad_v=False)
    psiT = model(xT, zT, tT, vT)
    psiT_z = torch.autograd.grad(psiT.sum(), zT, create_graph=False)[0]
    KT = mod.K_from_table(psiT)
    qzT = -KT * (psiT_z + 1.0)
    Qtop = L * torch.mean(qzT)

    # ---------- 5) 底边界 ----------
    xB = torch.rand(int(n_bnd), 1, device=mod.device, dtype=torch.float32) * L
    zB = mod.z_bed(xB)
    tB = torch.full_like(xB, float(t_val))
    vB = torch.full_like(xB, float(v_val))
    xB, zB, tB, vB = mod.make_leaf4(xB, zB, tB, vB, require_grad_v=False)
    psiB = model(xB, zB, tB, vB)
    psiB_x, psiB_z = torch.autograd.grad(psiB.sum(), (xB, zB), create_graph=False)
    KB = mod.K_from_table(psiB)
    qxB = -KB * psiB_x
    qzB = -KB * (psiB_z + 1.0)
    Qbed = L * torch.mean(m * qxB - qzB)

    res = Sdot + Qleft + Qright + Qtop + Qbed
    denom = torch.abs(Sdot) + torch.abs(Qleft) + torch.abs(Qright) + torch.abs(Qtop) + torch.abs(Qbed) + float(eps)
    MB_int = torch.abs(res) / denom

    return {
        'Sdot': float(Sdot.detach().cpu()),
        'Qleft': float(Qleft.detach().cpu()),
        'Qright': float(Qright.detach().cpu()),
        'Qtop': float(Qtop.detach().cpu()),
        'Qbed': float(Qbed.detach().cpu()),
        'MB_int': float(MB_int.detach().cpu()),
    }


def eval_mass_balance_proxy_local(mod, model, t_eval: float, v_val: float) -> Dict[str, float]:
    v = torch.full((int(PROXY_N), 1), float(v_val), device=mod.device, dtype=torch.float32)
    x, z, t, v = mod.sample_interior_day_parametric(
        int(PROXY_N), float(t_eval), float(t_eval),
        focus_line=None, end_ratio=0.0, bias_power=1.0,
        v=v, require_grad_v=False,
    )
    try:
        if hasattr(mod, 'eval_mass_balance_proxy'):
            out = mod.eval_mass_balance_proxy(model, x, z, t, v)
            return {'mb_proxy_mean': float(out['mb_mean']), 'mb_proxy_p95': float(out['mb_p95'])}
    except Exception:
        pass
    res = mod.pde_residual(model, x, z, t, v)
    a = res.detach().abs().cpu()
    return {'mb_proxy_mean': float(a.mean()), 'mb_proxy_p95': float(torch.quantile(a, 0.95))}


def eval_mass_balance_once(mod, model, t_eval: float, v_val: float, seed: int) -> Dict[str, float]:
    seed_everything(seed)
    if hasattr(mod, 'transient_mass_balance_integral'):
        out = mod.transient_mass_balance_integral(
            model,
            t_val=float(t_eval),
            v_val=float(v_val),
            n_int=int(MC_N_INT),
            n_bnd=int(MC_N_BND),
            eps=1e-12,
        )
    else:
        out = transient_mass_balance_integral_local(
            mod,
            model,
            t_val=float(t_eval),
            v_val=float(v_val),
            n_int=int(MC_N_INT),
            n_bnd=int(MC_N_BND),
            eps=1e-12,
        )
    return {k: float(v) for k, v in out.items()}


def eval_mass_balance_repeated(mod, model, t_eval: float, v_val: float, repeats: int = 5) -> Dict[str, float]:
    rows: List[Dict[str, float]] = []
    for i in range(int(repeats)):
        seed = int(MC_BASE_SEED + 100003 * i + round(abs(v_val) * 1000) + round(float(t_eval) * 1000))
        rows.append(eval_mass_balance_once(mod, model, t_eval, v_val, seed))

    df = pd.DataFrame(rows)
    out: Dict[str, float] = {}
    for col in ["Sdot", "Qleft", "Qright", "Qtop", "Qbed", "MB_int"]:
        out[col] = float(df[col].mean())
        out[f"{col}_std"] = float(df[col].std(ddof=0)) if len(df) > 1 else 0.0

    # 由均值重新组装整体残差与占比
    res = out["Sdot"] + out["Qleft"] + out["Qright"] + out["Qtop"] + out["Qbed"]
    abs_sum = abs(out["Sdot"]) + abs(out["Qleft"]) + abs(out["Qright"]) + abs(out["Qtop"]) + abs(out["Qbed"]) + 1e-12
    out["MB_residual"] = float(res)
    out["sum_abs_terms"] = float(abs_sum)
    out["MB_int_from_mean"] = float(abs(res) / abs_sum)

    out["share_Sdot"] = abs(out["Sdot"]) / abs_sum
    out["share_Qleft"] = abs(out["Qleft"]) / abs_sum
    out["share_Qright"] = abs(out["Qright"]) / abs_sum
    out["share_Qtop"] = abs(out["Qtop"]) / abs_sum
    out["share_Qbed"] = abs(out["Qbed"]) / abs_sum

    return out


def eval_mb_proxy(mod, model, t_eval: float, v_val: float) -> Dict[str, float]:
    return eval_mass_balance_proxy_local(mod, model, t_eval, v_val)


def summarize_scenario_full_period(df_case: pd.DataFrame) -> Dict[str, float]:
    """
    对单个工况的全部评估时刻做全时段累计汇总。

    E_signed:
        |∫ R(t) dt| / ∫ sum_abs_terms(t) dt
    E_abs:
         ∫ |R(t)| dt / ∫ sum_abs_terms(t) dt

    同时输出：
    - 瞬时 MB_int_from_mean 的 max / p50 / p75 / p90 / end
    - 各项累计通量：∫Sdot dt, ∫Qleft dt, ...
    - 各项“累计绝对值占比”：∫|Qi|dt / ∫sum_abs_terms dt
    """
    if df_case.empty:
        return {}

    # 只取累计所需列，并按 t 排序；若同一 t 有重复，则取均值
    cols = [
        "t_eval", "Sdot", "Qleft", "Qright", "Qtop", "Qbed",
        "MB_residual", "sum_abs_terms", "MB_int_from_mean"
    ]
    tmp = df_case[cols].copy()
    tmp = tmp.groupby("t_eval", as_index=False).mean(numeric_only=True).sort_values("t_eval")

    t = tmp["t_eval"].to_numpy(dtype=float)
    sdot = tmp["Sdot"].to_numpy(dtype=float)
    ql = tmp["Qleft"].to_numpy(dtype=float)
    qr = tmp["Qright"].to_numpy(dtype=float)
    qt = tmp["Qtop"].to_numpy(dtype=float)
    qb = tmp["Qbed"].to_numpy(dtype=float)
    res = tmp["MB_residual"].to_numpy(dtype=float)
    abs_terms = tmp["sum_abs_terms"].to_numpy(dtype=float)
    mbi = tmp["MB_int_from_mean"].to_numpy(dtype=float)

    out: Dict[str, float] = {}
    out["n_eval_used"] = int(len(t))
    out["t_start"] = float(t[0]) if len(t) > 0 else np.nan
    out["t_end"] = float(t[-1]) if len(t) > 0 else np.nan
    out["duration"] = float(t[-1] - t[0]) if len(t) > 1 else 0.0

    # 瞬时统计（不是全时段累计，只是辅助）
    out["MBint_max"] = float(np.nanmax(mbi)) if len(mbi) > 0 else np.nan
    out["MBint_p50"] = float(np.nanpercentile(mbi, 50)) if len(mbi) > 0 else np.nan
    out["MBint_p75"] = float(np.nanpercentile(mbi, 75)) if len(mbi) > 0 else np.nan
    out["MBint_p90"] = float(np.nanpercentile(mbi, 90)) if len(mbi) > 0 else np.nan
    out["MBint_end"] = float(mbi[-1]) if len(mbi) > 0 else np.nan
    out["MBint_tw_mean"] = float(_NP_TRAPEZOID(mbi, t) / max(t[-1] - t[0], 1e-12)) if len(t) > 1 else (float(mbi[0]) if len(mbi) == 1 else np.nan)

    if len(t) < 2:
        # 点太少，无法做时间积分
        out["cum_residual_signed"] = np.nan
        out["cum_residual_abs"] = np.nan
        out["cum_abs_terms"] = np.nan
        out["E_signed"] = np.nan
        out["E_abs"] = np.nan
        for key in ["cum_Sdot", "cum_Qleft", "cum_Qright", "cum_Qtop", "cum_Qbed"]:
            out[key] = np.nan
        for key in ["cum_share_Sdot", "cum_share_Qleft", "cum_share_Qright", "cum_share_Qtop", "cum_share_Qbed"]:
            out[key] = np.nan
        return out

    cum_sdot = float(_NP_TRAPEZOID(sdot, t))
    cum_ql = float(_NP_TRAPEZOID(ql, t))
    cum_qr = float(_NP_TRAPEZOID(qr, t))
    cum_qt = float(_NP_TRAPEZOID(qt, t))
    cum_qb = float(_NP_TRAPEZOID(qb, t))
    cum_res_signed = float(_NP_TRAPEZOID(res, t))
    cum_res_abs = float(_NP_TRAPEZOID(np.abs(res), t))
    cum_abs_terms = float(_NP_TRAPEZOID(abs_terms, t)) + 1e-12

    out["cum_Sdot"] = cum_sdot
    out["cum_Qleft"] = cum_ql
    out["cum_Qright"] = cum_qr
    out["cum_Qtop"] = cum_qt
    out["cum_Qbed"] = cum_qb
    out["cum_residual_signed"] = cum_res_signed
    out["cum_residual_abs"] = cum_res_abs
    out["cum_abs_terms"] = cum_abs_terms

    out["E_signed"] = float(abs(cum_res_signed) / cum_abs_terms)
    out["E_abs"] = float(cum_res_abs / cum_abs_terms)

    abs_sdot_int = float(_NP_TRAPEZOID(np.abs(sdot), t))
    abs_ql_int = float(_NP_TRAPEZOID(np.abs(ql), t))
    abs_qr_int = float(_NP_TRAPEZOID(np.abs(qr), t))
    abs_qt_int = float(_NP_TRAPEZOID(np.abs(qt), t))
    abs_qb_int = float(_NP_TRAPEZOID(np.abs(qb), t))
    abs_sum_int = abs_sdot_int + abs_ql_int + abs_qr_int + abs_qt_int + abs_qb_int + 1e-12

    out["cum_share_Sdot"] = abs_sdot_int / abs_sum_int
    out["cum_share_Qleft"] = abs_ql_int / abs_sum_int
    out["cum_share_Qright"] = abs_qr_int / abs_sum_int
    out["cum_share_Qtop"] = abs_qt_int / abs_sum_int
    out["cum_share_Qbed"] = abs_qb_int / abs_sum_int

    return out


# =============================================================================
# 3) 主程序
# =============================================================================

def summarize_scenario_console(df_case: pd.DataFrame, ignore_t0: bool = True) -> Dict[str, float]:
    """Return a compact scenario-level console summary."""
    out: Dict[str, float] = {}
    if df_case.empty:
        return out

    sub = df_case.sort_values("t_eval").copy()
    if ignore_t0:
        sub_nz = sub[sub["t_eval"] > 1e-12].copy()
        if not sub_nz.empty:
            sub = sub_nz

    if sub.empty:
        return out

    mbi = sub["MB_int_from_mean"].to_numpy(dtype=float)
    idx = int(np.nanargmax(mbi))
    worst = sub.iloc[idx]

    out["MBint_max_used"] = float(worst["MB_int_from_mean"])
    out["worst_eval_tag"] = str(worst["eval_tag"])
    out["worst_t_eval"] = float(worst["t_eval"])
    out["worst_frac"] = float(worst["t_over_Tend"])
    return out

def main() -> None:
    ensure_dir(OUT_DIR)
    fig_dir = os.path.join(OUT_DIR, "figures")
    ensure_dir(fig_dir)

    print("[INFO] 导入主程序 ...")
    mod = load_python_module_from_path(SOURCE_SCRIPT_PATH)
    override_steady_ic_if_needed(mod, STEADY_CKPT_OVERRIDE)

    print("[INFO] 加载瞬态主模型 checkpoint ...")
    model = load_main_model(mod, BEST_CKPT_PATH)

    summary_rows: List[Dict[str, float]] = []

    for v_val in V_LIST:
        rate_md = abs(float(v_val))
        tend = float(mod.Tend_of_v(torch.tensor([[float(v_val)]], device=mod.device)).item())
        schedule = get_eval_schedule_for_v(mod, v_val)
        print(f"\n[CASE] v={v_val:.3f} m/d (|v|={rate_md:.3f} m/d) -> TIME_MODE={TIME_MODE}, n_eval={len(schedule)}, T_end={tend:.3f} d")

        for item in schedule:
            t_eval = float(item["t_eval"])
            frac = float(item["frac"])
            eval_tag = str(item["eval_tag"])

            mb = eval_mass_balance_repeated(mod, model, t_eval, v_val, repeats=int(MC_REPEATS))
            row: Dict[str, float] = {
                "v": float(v_val),
                "rate_md": float(rate_md),
                "T_end": float(tend),
                "eval_index": int(item["eval_index"]),
                "t_eval": float(t_eval),
                "t_over_Tend": float(frac),
                "eval_tag": eval_tag,
                "day_like": item["day_like"],
                **mb,
            }

            if DO_MB_PROXY:
                try:
                    row.update(eval_mb_proxy(mod, model, t_eval, v_val))
                except Exception as e:
                    print(f"[WARN] mb_proxy 评估失败 @v={v_val}, t={t_eval}: {e}")
                    row["mb_proxy_mean"] = np.nan
                    row["mb_proxy_p95"] = np.nan

            summary_rows.append(row)
            if PRINT_EACH_EVAL:
                print(
                    f"  {eval_tag:>8s} | t={t_eval:6.3f} d | frac={frac:5.3f} | "
                    f"MB_residual={row['MB_residual']:+.3e}, MBint={row['MB_int_from_mean']:.3e}"
                )

    df = pd.DataFrame(summary_rows).sort_values(["rate_md", "t_eval", "eval_index"]).reset_index(drop=True)
    summary_csv = os.path.join(OUT_DIR, "global_mass_balance_summary.csv")
    df.to_csv(summary_csv, index=False, encoding="utf-8-sig")
    print(f"\n[OK] summary 已保存: {summary_csv}")

    # 最坏排序：以瞬时 MB_int_from_mean 为主
    rank_cols = [
        "rate_md", "v", "eval_tag", "t_eval", "t_over_Tend",
        "MB_residual", "sum_abs_terms", "MB_int", "MB_int_from_mean",
    ]

    ranking = df.sort_values(["MB_int_from_mean", "rate_md", "t_over_Tend"], ascending=[False, True, True])[rank_cols]
    ranking_csv = os.path.join(OUT_DIR, "global_mass_balance_ranking.csv")
    ranking.to_csv(ranking_csv, index=False, encoding="utf-8-sig")
    print(f"[OK] ranking 已保存: {ranking_csv}")

    # 新增：按工况汇总“全时段累计守恒”
    scenario_rows: List[Dict[str, float]] = []
    for v_val in V_LIST:
        sub = df[df["v"] == float(v_val)].copy()
        if sub.empty:
            continue
        rate_md = abs(float(v_val))
        tend = float(sub["T_end"].iloc[0])
        out = summarize_scenario_full_period(sub)
        row = {
            "v": float(v_val),
            "rate_md": float(rate_md),
            "T_end": float(tend),
            **out,
        }
        scenario_rows.append(row)

    scen = pd.DataFrame(scenario_rows).sort_values("rate_md").reset_index(drop=True)
    scen_csv = os.path.join(OUT_DIR, "global_mass_balance_scenario_summary.csv")
    scen.to_csv(scen_csv, index=False, encoding="utf-8-sig")
    print(f"[OK] 工况级累计守恒 summary 已保存: {scen_csv}")

    scen_rank_cols = [
        "rate_md", "v", "T_end", "n_eval_used", "duration",
        "E_signed", "E_abs",
        "MBint_max", "MBint_p50", "MBint_p75", "MBint_p90", "MBint_end", "MBint_tw_mean",
        "cum_residual_signed", "cum_residual_abs", "cum_abs_terms",
    ]
    scen_rank = scen.sort_values(["E_abs", "rate_md"], ascending=[False, True])[scen_rank_cols]
    scen_rank_csv = os.path.join(OUT_DIR, "global_mass_balance_scenario_ranking.csv")
    scen_rank.to_csv(scen_rank_csv, index=False, encoding="utf-8-sig")
    print(f"[OK] 工况级累计守恒 ranking 已保存: {scen_rank_csv}")

    if PRINT_SCENARIO_SUMMARY and not scen.empty:
        print("\n[KEY METRICS] 建议优先看这一段：")
        scen_sorted = scen.sort_values(["rate_md"]).copy()
        for _, r in scen_sorted.iterrows():
            console = summarize_scenario_console(df[df["rate_md"] == float(r["rate_md"])], ignore_t0=IGNORE_T0_IN_CONSOLE)
            worst_txt = ""
            if console:
                worst_txt = (
                    f" | worst_nonzero={console['MBint_max_used']:.3e}"
                    f" @ {console['worst_eval_tag']} (t={console['worst_t_eval']:.3f} d, frac={console['worst_frac']:.3f})"
                )
            print(
                f"|v|={float(r['rate_md']):.3f} m/d"
                f" | E_abs={float(r['E_abs']):.3e}"
                f" | E_signed={float(r['E_signed']):.3e}"
                f" | MBint_p90={float(r['MBint_p90']):.3e}"
                f" | MBint_end={float(r['MBint_end']):.3e}"
                f"{worst_txt}"
            )

    if PRINT_WORST_ROWS and not df.empty:
        for rate_md in sorted(df["rate_md"].unique().tolist()):
            sub = df[df["rate_md"] == rate_md].sort_values("MB_int_from_mean", ascending=False).head(int(TOPK_WORST))
            print(f"\n[WORST] |v|={rate_md:.3f} m/d 瞬时整体质量守恒最差的 {min(len(sub), int(TOPK_WORST))} 次评估：")
            cols = [
                "eval_tag", "t_eval", "t_over_Tend", "MB_residual", "MB_int_from_mean"
            ]
            print(sub[cols].to_string(index=False))

    if PRINT_WORST_ROWS and not scen.empty:
        print("\n[SCENARIO-RANK] 按全时段累计守恒 E_abs 从差到好排序：")
        cols = ["rate_md", "E_abs", "E_signed", "MBint_max", "MBint_p90", "MBint_end"]
        print(scen.sort_values(["E_abs", "rate_md"], ascending=[False, True])[cols].to_string(index=False))

    if SAVE_HEATMAPS and not df.empty:
        plot_heatmap(df, "MB_int_from_mean", os.path.join(fig_dir, "heatmap_MBint.png"),
                     "Global mass balance index (MB_int)", "MB_int")
        plot_heatmap(df, "MB_residual", os.path.join(fig_dir, "heatmap_MBresidual.png"),
                     "Global mass balance residual R(t)", "MB_residual")

    if SAVE_SCENARIO_PLOTS and not scen.empty:
        plot_scenario_curve(scen, "E_abs", os.path.join(fig_dir, "scenario_E_abs.png"),
                            "Full-period cumulative balance E_abs", "E_abs")
        plot_scenario_curve(scen, "E_signed", os.path.join(fig_dir, "scenario_E_signed.png"),
                            "Full-period cumulative balance E_signed", "E_signed")
        plot_scenario_curve(scen, "MBint_p90", os.path.join(fig_dir, "scenario_MBint_p90.png"),
                            "Instantaneous MB_int 90th percentile", "MBint_p90")

    print("\n[DONE] 坡体整体质量守恒检测完成。")
    print("解释时建议优先看：")
    print("  1) 工况级 E_abs / E_signed（全时段累计守恒）")
    print("  2) MBint_p90 / MBint_end（瞬时指标的分位与终点，而不是只看最大值）")
    print("  3) cum_share_Qbed（底边累计通量占比）")
    print("原有的瞬时 MB_int / MB_residual / share_Qbed 仍然保留，用于定位最坏时刻。")


if __name__ == "__main__":
    main()
