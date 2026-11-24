# -*- coding: utf-8 -*-
from __future__ import annotations

from pathlib import Path as _PaperPath
_PAPER_ROOT = _PaperPath(__file__).resolve().parents[2]


import glob
import json
import math
import os
import re
import warnings
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

try:
    import xgboost as xgb
except Exception:
    xgb = None


warnings.filterwarnings("ignore", category=UserWarning)


# ============================================================
# 基础常量：与“下降修改VG”PINN支线对齐
# ============================================================
SEED = 2025
np.random.seed(SEED)

theta_deg = 2.3
theta_rad = theta_deg * math.pi / 180.0
tan_theta = math.tan(theta_rad)

DOMAIN_L = 400.0
Z_TOP = 220.0
Z0_BED = 120.0
H_START = 175.0
DRAWDOWN_DH = 30.0
H_END = float(H_START) - float(DRAWDOWN_DH)
_DELTAH = float(H_START) - float(H_END)
V_MIN = -4.5
V_MAX = -1.0
KPA_PER_M = 9.80665
DAY_CAP_MODE = "drawdown_dh"  # "drawdown_dh" | "file"
WATER_LEVEL_MODE = "clamped_target"  # "clamped_target" | "uncapped_linear"


# ============================================================
# 路径接口：直接套用你的 PINN 目录形式
# 说明：
# 1) 训练/验证/预测数据路径按“下降修改VG”PINN主代码对齐
# 2) 输出目录放在脚本所在目录下，便于单独搬运到别的机器
# ============================================================
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_ROOT_DIR = os.path.join(SCRIPT_DIR, "XGBoost下降工况输出")
ARTIFACT_DIR = os.path.join(OUTPUT_ROOT_DIR, "artifacts")

TRAIN_CASES_ROOT = str(_PAPER_ROOT / 'GeoStudio/fields/drawdown/瞬态渗流场/训练及验证数据/压力水头数据')
TRAIN_CASE_DIR_REGEX = r"库水位下降\s*([0-9]+(?:\.[0-9]+)?)\s*md"
PHREATIC_ROOT_DIR = str(_PAPER_ROOT / 'GeoStudio/fields/drawdown/瞬态渗流场/训练及验证数据/浸润线数据')
PHREATIC_CSV_DIR = str(_PAPER_ROOT / 'GeoStudio/fields/drawdown/瞬态渗流场/预测数据/浸润线数据')
PRESSURE_ROOT_DIR_PRED = str(_PAPER_ROOT / 'GeoStudio/fields/drawdown/瞬态渗流场/预测数据/压力水头数据')

TRAIN_INCLUDE_VS = [-1.0, -2.0, -3.0]
VAL_INCLUDE_VS = [-1.5, -2.5]
PRED_EXCLUDE_VS = sorted({abs(v) for v in (TRAIN_INCLUDE_VS + VAL_INCLUDE_VS)})

FIELD_X_TARGETS = (
    1.0, 3.0, 5.0, 8.0, 12.0, 16.0,
    20.0, 30.0, 40.0, 60.0, 100.0, 200.0, 300.0, 380.0
)
FIELD_X_TOL = 3.0
FIELD_Z_FRACS = (0.15, 0.35, 0.55, 0.75, 0.9)
SPARSE_DAY_FRACS = (0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95)
SPARSE_POINTS = True
SPARSE_TRAIN_DAYS = True

PRESSURE_SHEET_NAME = 0
PRED_COL_NAME = "XGBoost_Prediction"
PINN_COMPAT_COL_NAME = "PINN_Prediction"
ERR_COL_NAME = "Absolute_Error"

PH_NX_PRED = 801
PH_NZ_PRED = 321
PH_METRIC_NX = 601
PH_METRIC_NZ = 1001
DRAW_FIGURES = True
FIG_EVERY_N_DAYS = 1
FIG_NX = 480
FIG_NZ = 240
FIG_DPI = 300
FIG_TRUE_STYLE = "both"
FIG_TRUE_STRIDE = 3
PH_SMOOTH_ENABLE = True
PH_SMOOTH_WINDOW = 11
PH_SMOOTH_PASSES = 2
ENABLE_PREDICTION_CACHE = True


# ============================================================
# XGBoost 配置
# ============================================================
XGB_PARAMS = {
    "tree_method": "hist",
    "device": "cuda",
    "objective": "reg:squarederror",
    "n_estimators": 5000,
    "learning_rate": 0.03,
    "max_depth": 10,
    "min_child_weight": 8,
    "subsample": 0.85,
    "colsample_bytree": 0.85,
    "reg_lambda": 2.0,
    "max_bin": 256,
    "random_state": SEED,
    "early_stopping_rounds": 150,
}


@dataclass
class DatasetBundle:
    X_train: np.ndarray
    y_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    summary: dict


PRESSURE_GRID_CACHE: Dict[Tuple[float, float, int, int], Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
PHREATIC_CACHE: Dict[Tuple[float, float, int, int], Tuple[np.ndarray, np.ndarray]] = {}


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def _format_v_token(v_abs: float) -> str:
    return f"{float(v_abs):.6f}".rstrip("0").rstrip(".")


def _infer_day_from_filename(path: str, regex_pat: str = r"day\s*([0-9]+)") -> Optional[int]:
    name = os.path.basename(str(path))
    m = re.search(regex_pat, name, flags=re.IGNORECASE)
    if m:
        try:
            return int(m.group(1))
        except Exception:
            return None
    m2 = re.search(r"([0-9]+)\s*(?:d|day)", name, flags=re.IGNORECASE)
    if m2:
        try:
            return int(m2.group(1))
        except Exception:
            return None
    return None


def _pick_col(df: pd.DataFrame, candidates: List[str]) -> Optional[str]:
    cols = {str(c).strip().lower(): c for c in df.columns}
    for cand in candidates:
        key = str(cand).strip().lower()
        if key in cols:
            return cols[key]
    for c in df.columns:
        lc = str(c).strip().lower()
        for cand in candidates:
            if str(cand).strip().lower() in lc:
                return c
    return None


def _parse_day_value(v) -> Optional[int]:
    try:
        return int(float(v))
    except Exception:
        try:
            m = re.search(r"([0-9]+)", str(v))
            return int(m.group(1)) if m else None
        except Exception:
            return None


def _clean_phreatic_xy(xs: np.ndarray, zs: np.ndarray, left_x_tol: float = 1e-3) -> Tuple[np.ndarray, np.ndarray]:
    xs = np.asarray(xs, dtype=float).reshape(-1)
    zs = np.asarray(zs, dtype=float).reshape(-1)
    if xs.size == 0 or zs.size == 0 or xs.size != zs.size:
        return np.asarray([], dtype=float), np.asarray([], dtype=float)
    m = np.isfinite(xs) & np.isfinite(zs)
    xs, zs = xs[m], zs[m]
    if xs.size <= 1:
        return xs, zs
    order = np.argsort(xs)
    xs, zs = xs[order], zs[order]
    keep = np.ones(xs.size, dtype=bool)
    left_mask = np.abs(xs) <= float(left_x_tol)
    if np.any(left_mask):
        idx = np.where(left_mask)[0]
        keep[idx[:-1]] = False
    xs = xs[keep]
    zs = zs[keep]
    if xs.size <= 1:
        return xs, zs
    xu, uidx = np.unique(xs, return_index=True)
    return xu, zs[uidx]


def _smooth_1d_reflect(y: np.ndarray, window: int) -> np.ndarray:
    y = np.asarray(y, dtype=float).reshape(-1)
    if y.size <= 2:
        return y.copy()
    window = int(max(1, window))
    if window % 2 == 0:
        window += 1
    if window <= 1 or y.size < window:
        return y.copy()
    pad = window // 2
    y_pad = np.pad(y, (pad, pad), mode="reflect")
    kernel = np.ones(window, dtype=float) / float(window)
    return np.convolve(y_pad, kernel, mode="valid")


def _smooth_phreatic_line(xs: np.ndarray, zs: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    xs = np.asarray(xs, dtype=float).reshape(-1)
    zs = np.asarray(zs, dtype=float).reshape(-1)
    if (not bool(PH_SMOOTH_ENABLE)) or xs.size < 5:
        return xs, zs
    out = zs.copy()
    for _ in range(int(max(1, PH_SMOOTH_PASSES))):
        out = _smooth_1d_reflect(out, int(PH_SMOOTH_WINDOW))
    out[0] = zs[0]
    out[-1] = zs[-1]
    return xs, out


def _safe_line_metrics(x_pred, y_pred, x_ref, y_ref) -> dict:
    x_pred = np.asarray(x_pred, dtype=float).reshape(-1)
    y_pred = np.asarray(y_pred, dtype=float).reshape(-1)
    x_ref = np.asarray(x_ref, dtype=float).reshape(-1)
    y_ref = np.asarray(y_ref, dtype=float).reshape(-1)
    if x_pred.size < 2 or x_ref.size < 2:
        return {"mae": np.nan, "rmse": np.nan, "max_abs": np.nan, "r2": np.nan, "n": 0}
    p_idx = np.argsort(x_pred)
    x_pred, y_pred = x_pred[p_idx], y_pred[p_idx]
    r_idx = np.argsort(x_ref)
    x_ref, y_ref = x_ref[r_idx], y_ref[r_idx]
    if np.any(np.diff(x_pred) == 0):
        xu, uidx = np.unique(x_pred, return_index=True)
        x_pred, y_pred = xu, y_pred[uidx]
    xmin = max(float(np.min(x_pred)), float(np.min(x_ref)))
    xmax = min(float(np.max(x_pred)), float(np.max(x_ref)))
    mask = (x_ref >= xmin) & (x_ref <= xmax)
    if int(mask.sum()) < 2:
        return {"mae": np.nan, "rmse": np.nan, "max_abs": np.nan, "r2": np.nan, "n": int(mask.sum())}
    x_eval = x_ref[mask]
    y_true = y_ref[mask]
    y_hat = np.interp(x_eval, x_pred, y_pred)
    err = y_hat - y_true
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    max_abs = float(np.max(np.abs(err)))
    ss_res = float(np.sum((y_true - y_hat) ** 2))
    ss_tot = float(np.sum((y_true - float(np.mean(y_true))) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 1e-12 else float("nan")
    return {"mae": mae, "rmse": rmse, "max_abs": max_abs, "r2": r2, "n": int(mask.sum())}


def t_end_days(v_val: float) -> float:
    return float(_DELTAH) / max(1e-12, abs(float(v_val)))


def Hres_of_t_v_np(day: np.ndarray, v: np.ndarray) -> np.ndarray:
    day = np.asarray(day, dtype=float)
    v = np.asarray(v, dtype=float)
    H_raw = float(H_START) + v * day
    if str(WATER_LEVEL_MODE).strip().lower() == "uncapped_linear":
        return H_raw
    return np.clip(H_raw, float(H_END), float(H_START))


def z_bed_np(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    return float(Z0_BED) + x * float(tan_theta)


def make_feature_matrix(x, z, day, v) -> Tuple[np.ndarray, List[str]]:
    x = np.asarray(x, dtype=np.float32).reshape(-1)
    z = np.asarray(z, dtype=np.float32).reshape(-1)
    day = np.asarray(day, dtype=np.float32).reshape(-1)
    v = np.asarray(v, dtype=np.float32).reshape(-1)

    L = float(DOMAIN_L)
    bed = z_bed_np(x).astype(np.float32)
    H = Hres_of_t_v_np(day, v).astype(np.float32)
    tend = np.asarray([t_end_days(vv) for vv in v], dtype=np.float32)
    tend = np.maximum(tend, 1e-6)

    feats = np.column_stack([
        x,
        z,
        day,
        v,
        x / L,
        (L - x) / L,
        bed,
        z - bed,
        float(Z_TOP) - z,
        H,
        z - H,
        day / tend,
    ]).astype(np.float32)
    names = [
        "x", "z", "day", "v",
        "x_over_L", "x_rev_over_L", "bed_z", "z_minus_bed",
        "top_minus_z", "H", "z_minus_H", "day_over_tend",
    ]
    return feats, names


def build_field_cache_from_excels(
    path_or_glob: str,
    sheet_name=0,
    x_col: str = "x_m",
    z_col: str = "y_m",
    psi_col: str = "pressure head",
    total_head_col: str = "TotalHead",
    filename_day_regex: str = r"day\s*([0-9]+)",
    value_is_total_head: bool = False,
    value_is_kpa: bool = False,
) -> Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray, float]]:
    if path_or_glob is None:
        return {}
    if os.path.isdir(path_or_glob):
        paths = sorted(glob.glob(os.path.join(path_or_glob, "*.xlsx")))
    else:
        paths = sorted(glob.glob(path_or_glob))
        if not paths and os.path.isfile(path_or_glob):
            paths = [path_or_glob]
    if not paths:
        raise FileNotFoundError(f"No Excel files found for: {path_or_glob}")

    cache = {}
    for p in paths:
        day = _infer_day_from_filename(p, regex_pat=filename_day_regex)
        if day is None:
            continue
        df = pd.read_excel(p, sheet_name=sheet_name)
        if df is None or len(df) == 0:
            continue
        x_c = _pick_col(df, [x_col, "x", "x(m)", "x (m)", "X"])
        z_c = _pick_col(df, [z_col, "y", "z", "y(m)", "z(m)", "y (m)", "z (m)", "Y", "Z"])
        psi_c = _pick_col(df, [psi_col, "pressure head", "pressure_head", "psi", "pressure"])
        th_c = _pick_col(df, [total_head_col, "totalhead", "total head", "total_head", "h"])
        if x_c is None or z_c is None:
            continue
        x_np = pd.to_numeric(df[x_c], errors="coerce").to_numpy(dtype=np.float64)
        z_np = pd.to_numeric(df[z_c], errors="coerce").to_numpy(dtype=np.float64)
        if value_is_total_head:
            if th_c is None:
                continue
            psi_np = pd.to_numeric(df[th_c], errors="coerce").to_numpy(dtype=np.float64) - z_np
        elif psi_c is not None:
            psi_np = pd.to_numeric(df[psi_c], errors="coerce").to_numpy(dtype=np.float64)
        elif th_c is not None:
            psi_np = pd.to_numeric(df[th_c], errors="coerce").to_numpy(dtype=np.float64) - z_np
        else:
            continue
        if value_is_kpa:
            psi_np = psi_np / float(KPA_PER_M)
        msk = np.isfinite(x_np) & np.isfinite(z_np) & np.isfinite(psi_np)
        x_np, z_np, psi_np = x_np[msk], z_np[msk], psi_np[msk]
        if x_np.size < 8:
            continue
        bed = z_bed_np(x_np)
        msk2 = (
            (x_np >= -1e-3) &
            (x_np <= float(DOMAIN_L) + 1e-3) &
            (z_np >= bed - 1e-3) &
            (z_np <= float(Z_TOP) + 1e-3)
        )
        x_np, z_np, psi_np = x_np[msk2], z_np[msk2], psi_np[msk2]
        if x_np.size < 8:
            continue
        abspsi = np.abs(psi_np[np.isfinite(psi_np)])
        psi_scale = max(float(np.nanpercentile(abspsi, 95)), 1.0) if abspsi.size else 1.0
        cache[int(day)] = (x_np, z_np, psi_np, psi_scale)
    return cache


def sparsify_field_cache_by_xz(
    cache: dict,
    x_targets=FIELD_X_TARGETS,
    x_tol: float = FIELD_X_TOL,
    z_fracs=FIELD_Z_FRACS,
    front_x_threshold: float = 40.0,
    front_zero_offsets=(8.0, 5.0, 3.0, 1.0, 0.0, -1.0, -3.0, -5.0, -10.0, -20.0),
    front_z_fracs=(0.1, 0.3, 0.5, 0.7, 0.85, 0.95),
) -> dict:
    out = {}
    for day, entry in cache.items():
        if entry is None or len(entry) < 4:
            continue
        x_np, z_np, psi_np, psi_scale = entry
        keep_idx: List[int] = []
        for xt in x_targets:
            band_idx = np.where(np.abs(x_np - float(xt)) <= float(x_tol))[0]
            if band_idx.size == 0:
                band_idx = np.array([int(np.argmin(np.abs(x_np - float(xt))))], dtype=int)
            xb = x_np[band_idx]
            zb = z_np[band_idx]
            psib = psi_np[band_idx]
            zmin, zmax = float(np.min(zb)), float(np.max(zb))
            if zmax - zmin < 1e-8:
                keep_idx.append(int(band_idx[0]))
                continue
            chosen_local: List[int] = []
            if float(xt) <= float(front_x_threshold) and band_idx.size >= 2:
                j_zero = int(np.argmin(np.abs(psib)))
                z_zero = float(zb[j_zero])
                z_targets = [np.clip(z_zero + float(dz), zmin, zmax) for dz in front_zero_offsets]
                for zt in z_targets:
                    chosen_local.append(int(np.argmin(np.abs(zb - float(zt)))))
                for fr in front_z_fracs:
                    zt = zmin + float(fr) * (zmax - zmin)
                    chosen_local.append(int(np.argmin(np.abs(zb - float(zt)))))
            else:
                z_targets = [zmin + float(fr) * (zmax - zmin) for fr in z_fracs]
                for zt in z_targets:
                    chosen_local.append(int(np.argmin(np.abs(zb - float(zt)))))
            chosen_local = sorted(set(chosen_local))
            keep_idx.extend([int(band_idx[j]) for j in chosen_local])
        if keep_idx:
            keep_idx = sorted(set(keep_idx))
            out[int(day)] = (
                x_np[keep_idx].copy(),
                z_np[keep_idx].copy(),
                psi_np[keep_idx].copy(),
                float(psi_scale),
            )
    return out


def _select_sparse_days(cache_v: dict, day_fracs=SPARSE_DAY_FRACS) -> dict:
    if not cache_v:
        return cache_v
    all_days = sorted(int(d) for d in cache_v.keys())
    if len(all_days) <= len(day_fracs):
        return cache_v
    t_end = max(all_days)
    selected = {0} if 0 in cache_v else set()
    for frac in day_fracs:
        target = int(round(float(frac) * float(t_end)))
        best = min(all_days, key=lambda d: abs(int(d) - int(target)))
        selected.add(int(best))
    return {int(d): cache_v[int(d)] for d in sorted(selected) if int(d) in cache_v}


def auto_build_multi_v_paths(
    parent_dir: str,
    dir_regex: str = TRAIN_CASE_DIR_REGEX,
    recursive: bool = False,
    v_min: Optional[float] = None,
    v_max: Optional[float] = None,
    include_vs: Optional[List[float]] = None,
    exclude_vs: Optional[List[float]] = None,
) -> Dict[float, str]:
    if parent_dir is None or not os.path.isdir(parent_dir):
        return {}
    rx = re.compile(str(dir_regex))
    patt = os.path.join(parent_dir, "**") if recursive else os.path.join(parent_dir, "*")
    dirs = [p for p in glob.glob(patt, recursive=recursive) if os.path.isdir(p)]
    out: Dict[float, str] = {}
    for d in dirs:
        name = os.path.basename(d)
        m = rx.search(name)
        if m is None:
            continue
        try:
            v = -abs(float(m.group(1)))
        except Exception:
            continue
        if v_min is not None and v < float(v_min) - 1e-9:
            continue
        if v_max is not None and v > float(v_max) + 1e-9:
            continue
        if include_vs is not None and all(abs(v - float(a)) > 1e-6 for a in include_vs):
            continue
        if exclude_vs is not None and any(abs(v - float(a)) <= 1e-6 for a in exclude_vs):
            continue
        if (v not in out) or (len(name) < len(os.path.basename(out[v]))):
            out[float(v)] = d
    return dict(sorted(out.items(), key=lambda kv: kv[0]))


def build_phreatic_cache_from_table(path: str) -> Dict[int, Tuple[np.ndarray, np.ndarray]]:
    if path is None or not os.path.exists(path):
        raise FileNotFoundError(path)
    ext = os.path.splitext(path)[1].lower()
    if ext == ".csv":
        df = pd.read_csv(path)
    else:
        df = pd.read_excel(path, sheet_name=0)
    x_col = _pick_col(df, ["x", "x_m", "x (m)", "x(m)", "X"])
    z_col = _pick_col(df, ["y", "z", "y_m", "z_m", "y (m)", "z (m)", "Y", "Z"])
    day_col = _pick_col(df, ["day", "t", "time", "day_index", "dayid"])
    if x_col is None or z_col is None:
        raise ValueError(f"Cannot find x/z columns in {path}")
    if day_col is None:
        d0 = _infer_day_from_filename(path)
        df["_day_"] = 0 if d0 is None else int(d0)
        day_col = "_day_"
    out = {}
    for dval, g in df.groupby(day_col):
        dd = _parse_day_value(dval)
        if dd is None:
            continue
        xs = g[x_col].to_numpy(dtype=float).reshape(-1)
        zs = g[z_col].to_numpy(dtype=float).reshape(-1)
        xs, zs = _clean_phreatic_xy(xs, zs)
        if xs.size >= 2:
            order = np.argsort(xs)
            out[int(dd)] = (xs[order], zs[order])
    return out


def _parse_v_from_name(name: str) -> Optional[float]:
    if name is None:
        return None
    s = str(name)
    m = re.search(r"库水位\s*下降\s*([0-9]+(?:\.[0-9]+)?)\s*md", s)
    if m is None:
        m = re.search(r"下降\s*([0-9]+(?:\.[0-9]+)?)\s*md", s)
    if m is None:
        m = re.search(r"([0-9]+(?:\.[0-9]+)?)\s*md", s)
    if m is None:
        return None
    try:
        return -abs(float(m.group(1)))
    except Exception:
        return None


def build_phreatic_cache_multi_from_folder(phreatic_root_dir: str, restrict_vs: Optional[List[float]] = None) -> Dict[float, dict]:
    if phreatic_root_dir is None or not os.path.isdir(phreatic_root_dir):
        raise FileNotFoundError(phreatic_root_dir)
    files: List[str] = []
    for pat in ("**/*.csv", "**/*.xlsx", "**/*.xls"):
        files.extend(glob.glob(os.path.join(phreatic_root_dir, pat), recursive=True))
    restrict_set = set(float(v) for v in restrict_vs) if restrict_vs is not None else None
    out: Dict[float, dict] = {}
    for fp in sorted(files):
        base = os.path.basename(fp)
        parent = os.path.basename(os.path.dirname(fp))
        v = _parse_v_from_name(base) or _parse_v_from_name(parent)
        if v is None:
            continue
        if restrict_set is not None and float(v) not in restrict_set:
            continue
        day_cache = build_phreatic_cache_from_table(fp)
        if not day_cache:
            continue
        out.setdefault(float(v), {})
        for day, value in day_cache.items():
            out[float(v)][int(day)] = value
    return out


def _downsample_curve_by_count(xs: np.ndarray, zs: np.ndarray, max_points: int) -> Tuple[np.ndarray, np.ndarray]:
    xs = np.asarray(xs, dtype=float).reshape(-1)
    zs = np.asarray(zs, dtype=float).reshape(-1)
    if xs.size <= int(max_points):
        return xs, zs
    idx = np.linspace(0, xs.size - 1, int(max_points)).astype(int)
    return xs[idx], zs[idx]


def _assemble_train_samples(pressure_cache_by_v: Dict[float, dict], phreatic_cache_by_v: Dict[float, dict]) -> Tuple[np.ndarray, np.ndarray, dict]:
    xs_list: List[np.ndarray] = []
    zs_list: List[np.ndarray] = []
    ds_list: List[np.ndarray] = []
    vs_list: List[np.ndarray] = []
    ys_list: List[np.ndarray] = []
    case_summary = []

    for v_val in sorted(pressure_cache_by_v.keys()):
        cache_v = pressure_cache_by_v.get(float(v_val), {})
        ph_v = phreatic_cache_by_v.get(float(v_val), {})
        n_press_total = 0
        n_ph_total = 0
        for day in sorted(cache_v.keys()):
            x_np, z_np, psi_np, _ = cache_v[int(day)]
            n_day_pressure = int(x_np.size)
            if n_day_pressure <= 0:
                continue
            xs_list.append(np.asarray(x_np, dtype=float))
            zs_list.append(np.asarray(z_np, dtype=float))
            ds_list.append(np.full(n_day_pressure, int(day), dtype=float))
            vs_list.append(np.full(n_day_pressure, float(v_val), dtype=float))
            ys_list.append(np.asarray(psi_np, dtype=float))
            n_press_total += n_day_pressure

            if int(day) in ph_v:
                xp, zp = ph_v[int(day)]
                xp, zp = _downsample_curve_by_count(xp, zp, max_points=max(2, n_day_pressure))
                if xp.size >= 2:
                    xs_list.append(np.asarray(xp, dtype=float))
                    zs_list.append(np.asarray(zp, dtype=float))
                    ds_list.append(np.full(xp.size, int(day), dtype=float))
                    vs_list.append(np.full(xp.size, float(v_val), dtype=float))
                    ys_list.append(np.zeros(xp.size, dtype=float))
                    n_ph_total += int(xp.size)
        case_summary.append({
            "v": float(v_val),
            "pressure_samples": int(n_press_total),
            "phreatic_zero_samples": int(n_ph_total),
            "days": sorted(int(d) for d in cache_v.keys()),
        })

    x_all = np.concatenate(xs_list, axis=0)
    z_all = np.concatenate(zs_list, axis=0)
    d_all = np.concatenate(ds_list, axis=0)
    v_all = np.concatenate(vs_list, axis=0)
    y_all = np.concatenate(ys_list, axis=0)
    X_all, feature_names = make_feature_matrix(x_all, z_all, d_all, v_all)
    return X_all, y_all.astype(np.float32), {
        "feature_names": feature_names,
        "case_summary": case_summary,
        "n_total": int(y_all.size),
    }


def _assemble_val_samples(val_cache_by_v: Dict[float, dict]) -> Tuple[np.ndarray, np.ndarray, dict]:
    xs_list: List[np.ndarray] = []
    zs_list: List[np.ndarray] = []
    ds_list: List[np.ndarray] = []
    vs_list: List[np.ndarray] = []
    ys_list: List[np.ndarray] = []
    case_summary = []

    for v_val in sorted(val_cache_by_v.keys()):
        cache_v = val_cache_by_v.get(float(v_val), {})
        n_total = 0
        for day in sorted(cache_v.keys()):
            x_np, z_np, psi_np, _ = cache_v[int(day)]
            if x_np.size <= 0:
                continue
            xs_list.append(np.asarray(x_np, dtype=float))
            zs_list.append(np.asarray(z_np, dtype=float))
            ds_list.append(np.full(x_np.size, int(day), dtype=float))
            vs_list.append(np.full(x_np.size, float(v_val), dtype=float))
            ys_list.append(np.asarray(psi_np, dtype=float))
            n_total += int(x_np.size)
        case_summary.append({"v": float(v_val), "pressure_samples": int(n_total), "days": sorted(int(d) for d in cache_v.keys())})

    x_all = np.concatenate(xs_list, axis=0)
    z_all = np.concatenate(zs_list, axis=0)
    d_all = np.concatenate(ds_list, axis=0)
    v_all = np.concatenate(vs_list, axis=0)
    y_all = np.concatenate(ys_list, axis=0)
    X_all, feature_names = make_feature_matrix(x_all, z_all, d_all, v_all)
    return X_all, y_all.astype(np.float32), {
        "feature_names": feature_names,
        "case_summary": case_summary,
        "n_total": int(y_all.size),
    }


def build_drawdown_dataset_bundle() -> DatasetBundle:
    train_paths = auto_build_multi_v_paths(
        TRAIN_CASES_ROOT,
        TRAIN_CASE_DIR_REGEX,
        recursive=False,
        v_min=float(V_MIN),
        v_max=float(V_MAX),
        include_vs=TRAIN_INCLUDE_VS,
    )
    val_paths = auto_build_multi_v_paths(
        TRAIN_CASES_ROOT,
        TRAIN_CASE_DIR_REGEX,
        recursive=False,
        v_min=float(V_MIN),
        v_max=float(V_MAX),
        include_vs=VAL_INCLUDE_VS,
        exclude_vs=TRAIN_INCLUDE_VS,
    )
    print(f"[INFO] Training cases: V={len(train_paths)} Vs={sorted(train_paths.keys())}")
    print(f"[INFO] Validation cases: V={len(val_paths)} Vs={sorted(val_paths.keys())}")

    train_pressure_cache = {}
    sparse_overview = []
    for v_val, path in train_paths.items():
        cache_v = build_field_cache_from_excels(path, sheet_name=0, filename_day_regex=r"day\s*([0-9]+)")
        if str(DAY_CAP_MODE).strip().lower() == "drawdown_dh":
            t_end_cap = int(math.floor(float(_DELTAH) / max(1e-12, abs(float(v_val)))))
            cache_v = {int(d): cache_v[int(d)] for d in cache_v.keys() if int(d) <= t_end_cap}
        n_days_full = len(cache_v)
        n_pts_full = int(sum(cache_v[d][0].size for d in cache_v)) if cache_v else 0
        if SPARSE_TRAIN_DAYS:
            cache_v = _select_sparse_days(cache_v)
        if SPARSE_POINTS:
            cache_v = sparsify_field_cache_by_xz(cache_v)
        n_days_sparse = len(cache_v)
        n_pts_sparse = int(sum(cache_v[d][0].size for d in cache_v)) if cache_v else 0
        sparse_overview.append({
            "v": float(v_val),
            "n_days_full": int(n_days_full),
            "n_pts_full": int(n_pts_full),
            "n_days_sparse": int(n_days_sparse),
            "n_pts_sparse": int(n_pts_sparse),
            "days_sparse": sorted(int(d) for d in cache_v.keys()),
        })
        print(f"[SPARSE] v={float(v_val):g}: days {n_days_full}->{n_days_sparse}, points {n_pts_full}->{n_pts_sparse}")
        train_pressure_cache[float(v_val)] = cache_v

    val_pressure_cache = {}
    for v_val, path in val_paths.items():
        cache_v = build_field_cache_from_excels(path, sheet_name=0, filename_day_regex=r"day\s*([0-9]+)")
        if str(DAY_CAP_MODE).strip().lower() == "drawdown_dh":
            t_end_cap = int(math.floor(float(_DELTAH) / max(1e-12, abs(float(v_val)))))
            cache_v = {int(d): cache_v[int(d)] for d in cache_v.keys() if int(d) <= t_end_cap}
        val_pressure_cache[float(v_val)] = cache_v

    train_phreatic_cache = build_phreatic_cache_multi_from_folder(PHREATIC_ROOT_DIR, restrict_vs=TRAIN_INCLUDE_VS)
    for v_val in list(train_phreatic_cache.keys()):
        if str(DAY_CAP_MODE).strip().lower() == "drawdown_dh":
            t_end_cap = int(math.floor(float(_DELTAH) / max(1e-12, abs(float(v_val)))))
            cache_v = {int(d): train_phreatic_cache[v_val][int(d)] for d in train_phreatic_cache[v_val].keys() if int(d) <= t_end_cap}
        else:
            cache_v = {int(d): train_phreatic_cache[v_val][int(d)] for d in train_phreatic_cache[v_val].keys()}
        if SPARSE_TRAIN_DAYS:
            allowed_days = set(train_pressure_cache.get(float(v_val), {}).keys())
            cache_v = {d: cache_v[d] for d in cache_v if d in allowed_days}
        train_phreatic_cache[float(v_val)] = cache_v

    X_train, y_train, train_info = _assemble_train_samples(train_pressure_cache, train_phreatic_cache)
    X_val, y_val, val_info = _assemble_val_samples(val_pressure_cache)
    summary = {
        "train_paths": {str(k): v for k, v in train_paths.items()},
        "val_paths": {str(k): v for k, v in val_paths.items()},
        "sparse_overview": sparse_overview,
        "train_info": train_info,
        "val_info": val_info,
        "sparse_config": {
            "SPARSE_POINTS": bool(SPARSE_POINTS),
            "SPARSE_TRAIN_DAYS": bool(SPARSE_TRAIN_DAYS),
            "FIELD_X_TARGETS": list(FIELD_X_TARGETS),
            "FIELD_X_TOL": float(FIELD_X_TOL),
            "FIELD_Z_FRACS": list(FIELD_Z_FRACS),
            "SPARSE_DAY_FRACS": list(SPARSE_DAY_FRACS),
        },
    }
    return DatasetBundle(X_train=X_train, y_train=y_train, X_val=X_val, y_val=y_val, summary=summary)


def ensure_xgboost_gpu_ready() -> None:
    if xgb is None:
        raise ImportError("未检测到 xgboost，请先在目标机器安装 xgboost 再运行该脚本。")
    try:
        X_small = np.array([[0.0, 0.0], [1.0, 1.0]], dtype=np.float32)
        y_small = np.array([0.0, 1.0], dtype=np.float32)
        test_model = xgb.XGBRegressor(
            tree_method="hist",
            device="cuda",
            objective="reg:squarederror",
            n_estimators=1,
            learning_rate=0.3,
            max_depth=2,
            random_state=SEED,
        )
        test_model.fit(X_small, y_small, verbose=False)
    except Exception as e:
        raise RuntimeError("XGBoost GPU 检查失败。该脚本默认要求 CUDA GPU，且不会自动回退 CPU。") from e


def train_xgboost_model(bundle: DatasetBundle):
    ensure_xgboost_gpu_ready()
    model = xgb.XGBRegressor(**XGB_PARAMS)
    print(f"[INFO] Train samples={bundle.X_train.shape[0]}  Val samples={bundle.X_val.shape[0]}")
    model.fit(
        bundle.X_train,
        bundle.y_train,
        eval_set=[(bundle.X_val, bundle.y_val)],
        verbose=50,
    )
    best_iteration = getattr(model, "best_iteration", None)
    best_score = getattr(model, "best_score", None)
    return model, best_iteration, best_score


def predict_pressure(model, x, z, day: float, v_val: float) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32).reshape(-1)
    z = np.asarray(z, dtype=np.float32).reshape(-1)
    d = np.full(x.size, float(day), dtype=np.float32)
    v = np.full(x.size, float(v_val), dtype=np.float32)
    X, _ = make_feature_matrix(x, z, d, v)
    pred = model.predict(X)
    return np.asarray(pred, dtype=float).reshape(-1)


def append_xgb_prediction_to_pressure_head_excel(
    model,
    in_xlsx: str,
    out_xlsx: str,
    day: int,
    v_val: float,
    pred_col: str = PRED_COL_NAME,
    pinn_compat_col: str = PINN_COMPAT_COL_NAME,
    err_col: str = ERR_COL_NAME,
) -> dict:
    df = pd.read_excel(in_xlsx, sheet_name=PRESSURE_SHEET_NAME)
    x_col = _pick_col(df, ["x_m", "x", "x(m)", "x (m)", "X"])
    z_col = _pick_col(df, ["y_m", "y", "z", "z_m", "y(m)", "y (m)", "z (m)", "Y", "Z"])
    psi_true_col = _pick_col(df, ["pressure head", "pressure_head", "psi", "pressure", "phead"])
    if x_col is None or z_col is None:
        raise ValueError(f"Cannot find x/z columns in {in_xlsx}.")
    x = df[x_col].to_numpy(dtype=float).reshape(-1)
    z = df[z_col].to_numpy(dtype=float).reshape(-1)
    pred = predict_pressure(model, x, z, day=int(day), v_val=float(v_val))
    df[pred_col] = pred
    df[pinn_compat_col] = pred
    metrics = {"in_xlsx": str(in_xlsx), "out_xlsx": str(out_xlsx), "day": int(day), "v": float(v_val), "n": int(pred.size)}
    if psi_true_col is not None:
        y = df[psi_true_col].to_numpy(dtype=float).reshape(-1)
        err = pred - y
        abs_err = np.abs(err)
        df[err_col] = abs_err
        ss_tot = float(np.sum((y - float(np.mean(y))) ** 2))
        ss_res = float(np.sum(err ** 2))
        metrics.update({
            "mae": float(np.mean(abs_err)),
            "rmse": float(np.sqrt(np.mean(err ** 2))),
            "max_abs": float(np.max(abs_err)),
            "r2": float(1.0 - ss_res / ss_tot) if ss_tot > 1e-12 else float("nan"),
            "psi_true_col": str(psi_true_col),
        })
    else:
        df[err_col] = np.nan
    ensure_dir(os.path.dirname(out_xlsx))
    df.to_excel(out_xlsx, index=False)
    return metrics


def _get_pressure_grid_xgb(model, day: int, v_val: float, nx: int, nz: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    key = (float(day), float(v_val), int(nx), int(nz))
    if bool(ENABLE_PREDICTION_CACHE) and key in PRESSURE_GRID_CACHE:
        return PRESSURE_GRID_CACHE[key]

    xs = np.linspace(0.0, float(DOMAIN_L), int(nx), dtype=np.float64)
    x_blocks: List[np.ndarray] = []
    z_blocks: List[np.ndarray] = []
    for x0 in xs:
        zb = float(z_bed_np(np.array([x0]))[0])
        zcol = np.linspace(zb, float(Z_TOP), int(nz), dtype=np.float64)
        xcol = np.full(zcol.size, float(x0), dtype=np.float64)
        x_blocks.append(xcol)
        z_blocks.append(zcol)

    x_flat = np.concatenate(x_blocks, axis=0)
    z_flat = np.concatenate(z_blocks, axis=0)
    psi_flat = predict_pressure(model, x_flat, z_flat, day=float(day), v_val=float(v_val))

    X = np.stack(x_blocks, axis=0).T
    Z = np.stack(z_blocks, axis=0).T
    P = np.reshape(psi_flat, (int(nx), int(nz))).T

    if bool(ENABLE_PREDICTION_CACHE):
        PRESSURE_GRID_CACHE[key] = (X, Z, P)
    return X, Z, P


def _get_phreatic_line_cached_xgb(model, day: int, v_val: float, nx: int, nz: int) -> Tuple[np.ndarray, np.ndarray]:
    key = (float(day), float(v_val), int(nx), int(nz))
    if bool(ENABLE_PREDICTION_CACHE) and key in PHREATIC_CACHE:
        return PHREATIC_CACHE[key]

    X, Z, P = _get_pressure_grid_xgb(model, day=int(day), v_val=float(v_val), nx=int(nx), nz=int(nz))
    x_out: List[float] = []
    z_out: List[float] = []
    for j in range(P.shape[1]):
        psi = P[:, j]
        z_grid = Z[:, j]
        z_pick = None
        for i in range(z_grid.size - 2, -1, -1):
            if (psi[i] == 0.0) or (psi[i + 1] == 0.0) or (psi[i] * psi[i + 1] <= 0.0):
                z0, z1 = float(z_grid[i]), float(z_grid[i + 1])
                p0, p1 = float(psi[i]), float(psi[i + 1])
                if abs(p1 - p0) > 1e-12:
                    z_pick = z0 - p0 * (z1 - z0) / (p1 - p0)
                else:
                    z_pick = 0.5 * (z0 + z1)
                break
        if z_pick is None:
            z_pick = float(z_grid[int(np.argmin(np.abs(psi)))])
        x_out.append(float(X[0, j]))
        z_out.append(float(z_pick))

    xp, zp = _clean_phreatic_xy(np.asarray(x_out), np.asarray(z_out))
    xp, zp = _smooth_phreatic_line(xp, zp)
    if bool(ENABLE_PREDICTION_CACHE):
        PHREATIC_CACHE[key] = (xp, zp)
    return xp, zp


def predict_phreatic_line_xgb(model, day: int, v_val: float, nx: int = 401, nz: int = 801) -> Tuple[np.ndarray, np.ndarray]:
    return _get_phreatic_line_cached_xgb(model, day=int(day), v_val=float(v_val), nx=int(nx), nz=int(nz))


def export_predicted_phreatic_to_excel_xgb(model, day: int, v_val: float, x_ref, out_path: str) -> pd.DataFrame:
    x_ref = np.asarray(x_ref, dtype=float).reshape(-1)
    xp, zp = predict_phreatic_line_xgb(model, day=int(day), v_val=float(v_val), nx=PH_NX_PRED, nz=PH_NZ_PRED)
    if xp.size < 2:
        raise ValueError("Predicted phreatic line is too short.")
    y_pred = np.interp(x_ref, xp, zp, left=np.nan, right=np.nan)
    day_col = f"DAY{int(day)}"
    df = pd.DataFrame({day_col: np.full_like(x_ref, int(day), dtype=int), "x": x_ref, "y": y_pred})
    ensure_dir(os.path.dirname(out_path))
    df.to_excel(out_path, index=False)
    return df


def export_phreatic_pred_vs_true_to_excel_xgb(model, ph_cache: dict, day: int, v_val: float, out_xlsx: str) -> Optional[dict]:
    if ph_cache is None or int(day) not in ph_cache:
        return None
    x_ref, z_ref = ph_cache[int(day)]
    x_ref, z_ref = _clean_phreatic_xy(x_ref, z_ref)
    xp, zp = _get_phreatic_line_cached_xgb(model, day=int(day), v_val=float(v_val), nx=int(PH_METRIC_NX), nz=int(PH_METRIC_NZ))
    if xp.size < 2 or x_ref.size < 2:
        return None
    xmin = max(float(np.min(xp)), float(np.min(x_ref)))
    xmax = min(float(np.max(xp)), float(np.max(x_ref)))
    mask = (x_ref >= xmin) & (x_ref <= xmax)
    if int(mask.sum()) < 2:
        return None
    x_eval = x_ref[mask]
    z_true = z_ref[mask]
    z_pred = np.interp(x_eval, xp, zp)
    err = z_pred - z_true
    abs_err = np.abs(err)
    j = int(np.argmax(abs_err))
    df = pd.DataFrame({
        "day": np.full_like(x_eval, int(day), dtype=int),
        "x": x_eval,
        "z_true": z_true,
        "z_pred": z_pred,
        "err": err,
        "abs_err": abs_err,
    })
    ensure_dir(os.path.dirname(out_xlsx))
    df.to_excel(out_xlsx, index=False)
    ss_tot = float(np.sum((z_true - float(np.mean(z_true))) ** 2))
    ss_res = float(np.sum(err ** 2))
    return {
        "mae": float(np.mean(abs_err)),
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "max_abs": float(np.max(abs_err)),
        "r2": float(1.0 - ss_res / ss_tot) if ss_tot > 1e-12 else float("nan"),
        "n": int(x_eval.size),
        "max_x": float(x_eval[j]),
    }


def eval_phreatic_against_cache_xgb(model, ph_cache: dict, day: int, v_val: float, front_x_max: float = 80.0) -> Optional[dict]:
    if ph_cache is None or int(day) not in ph_cache:
        return None
    x_ref, z_ref = ph_cache[int(day)]
    xp, zp = _get_phreatic_line_cached_xgb(model, day=int(day), v_val=float(v_val), nx=int(PH_METRIC_NX), nz=int(PH_METRIC_NZ))
    if xp.size < 2 or np.asarray(x_ref).size < 2:
        return None
    out = _safe_line_metrics(xp, zp, x_ref, z_ref)
    x_ref = np.asarray(x_ref, dtype=float).reshape(-1)
    z_ref = np.asarray(z_ref, dtype=float).reshape(-1)
    front_mask = x_ref <= float(front_x_max)
    if int(front_mask.sum()) >= 2:
        front = _safe_line_metrics(xp, zp, x_ref[front_mask], z_ref[front_mask])
        out.update({
            "front_x_max": float(front_x_max),
            "mae_front": front["mae"],
            "rmse_front": front["rmse"],
            "max_abs_front": front["max_abs"],
            "r2_front": front["r2"],
            "n_front": front["n"],
        })
    return out


def plot_cloud_and_phreatic_xgb(model, day: int, v_val: float, true_line=None, save_path: Optional[str] = None) -> None:
    X, Z, P = _get_pressure_grid_xgb(model, day=int(day), v_val=float(v_val), nx=int(FIG_NX), nz=int(FIG_NZ))
    xp, zp = _get_phreatic_line_cached_xgb(model, day=int(day), v_val=float(v_val), nx=int(PH_METRIC_NX), nz=int(PH_METRIC_NZ))
    plt.figure(figsize=(14, 6))
    levels = np.linspace(float(np.min(P)), float(np.max(P)), 120)
    cf = plt.contourf(X, Z, P, levels=levels, cmap="jet", extend="both")
    plt.colorbar(cf, label="Pressure head psi (m)")
    if true_line is not None:
        xt, zt = true_line
        xt, zt = _clean_phreatic_xy(xt, zt)
        stride = max(1, int(FIG_TRUE_STRIDE))
        if FIG_TRUE_STYLE in ("line", "both"):
            plt.plot(xt, zt, color="k", linewidth=2.2, linestyle=":", alpha=0.95, label="True phreatic", zorder=6)
        if FIG_TRUE_STYLE in ("scatter", "both"):
            plt.scatter(xt[::stride], zt[::stride], s=10, c="k", marker="o", alpha=0.9, zorder=6)
    if xp.size >= 2:
        plt.plot(xp, zp, color="r", linewidth=2.5, linestyle="-", alpha=0.95, label="Predicted phreatic", zorder=7)
    plt.xlabel("x (m)")
    plt.ylabel("z (m)")
    plt.legend()
    plt.tight_layout()
    if save_path is not None:
        ensure_dir(os.path.dirname(save_path))
        plt.savefig(save_path, dpi=int(FIG_DPI), bbox_inches="tight")
    plt.close()


def discover_phreatic_files_pred(phreatic_dir: str) -> dict:
    if not os.path.isdir(phreatic_dir):
        print(f"[WARN] PHREATIC_CSV_DIR not found: {phreatic_dir}")
        return {}
    cands = []
    for pat in ("*.csv", "*.xlsx", "*.xls"):
        cands.extend(glob.glob(os.path.join(phreatic_dir, pat)))
    out = {}
    for fp in sorted(cands):
        info = _parse_case_info_from_name(os.path.basename(fp))
        if info is not None:
            out[_case_key(*info)] = fp
    return out


def discover_pressure_case_dirs_pred(pressure_root: str) -> dict:
    if not os.path.isdir(pressure_root):
        print(f"[WARN] PRESSURE_ROOT_DIR_PRED not found: {pressure_root}")
        return {}
    out = {}
    for name in sorted(os.listdir(pressure_root)):
        full = os.path.join(pressure_root, name)
        if not os.path.isdir(full):
            continue
        info = _parse_case_info_from_name(name)
        if info is not None:
            out[_case_key(*info)] = full
    return out


def list_day_excels_pred(case_dir: str) -> List[Tuple[int, str]]:
    items = []
    for fp in glob.glob(os.path.join(case_dir, "*.xlsx")):
        day = _infer_day_from_filename(fp)
        if day is not None:
            items.append((int(day), fp))
    return sorted(items, key=lambda x: x[0])


def read_xref_by_day_from_phreatic_file(ph_file: str) -> Tuple[Optional[dict], np.ndarray]:
    ext = os.path.splitext(ph_file)[1].lower()
    if ext == ".csv":
        df = pd.read_csv(ph_file)
    else:
        df = pd.read_excel(ph_file, sheet_name=0)
    x_col = _pick_col(df, ["x", "x_m", "x (m)", "x(m)"])
    day_col = _pick_col(df, ["day", "t", "time", "day_index", "dayid"])
    if x_col is None:
        raise ValueError(f"Cannot find x column in {ph_file}")
    if day_col is None:
        xarr = np.unique(df[x_col].to_numpy(dtype=float).reshape(-1))
        xarr.sort()
        return None, xarr
    out = {}
    for dval, g in df.groupby(day_col):
        dd = _parse_day_value(dval)
        if dd is None:
            continue
        xarr = np.unique(g[x_col].to_numpy(dtype=float).reshape(-1))
        xarr.sort()
        if xarr.size >= 2:
            out[int(dd)] = xarr
    allx = np.unique(df[x_col].to_numpy(dtype=float).reshape(-1))
    allx.sort()
    return out if out else None, allx


def _parse_case_info_from_name(name: str) -> Optional[Tuple[str, str]]:
    s = str(name)
    pats = [
        ("drawdown", r"库水位\s*下降\s*([0-9]+(?:\.[0-9]+)?)\s*md"),
        ("drawdown", r"下降\s*([0-9]+(?:\.[0-9]+)?)\s*md"),
        ("drawdown", r"下降\s*([0-9]+(?:\.[0-9]+)?)"),
    ]
    for direction, pat in pats:
        m = re.search(pat, s)
        if m:
            return direction, m.group(1)
    m = re.search(r"([0-9]+(?:\.[0-9]+)?)\s*md", s)
    if m and ("上升" not in s):
        return "drawdown", m.group(1)
    return None


def _case_key(direction: str, tok: str) -> Tuple[str, float]:
    return str(direction), round(float(tok), 6)


def _drawdown_max_day(v_abs: float, drawdown_dh: float) -> int:
    if float(v_abs) <= 0.0:
        return 0
    return int(math.floor(float(drawdown_dh) / float(v_abs) + 1e-12))


def save_feature_importance(model, feature_names: List[str], out_csv: str) -> None:
    booster = model.get_booster()
    score = booster.get_score(importance_type="gain")
    rows = []
    for idx, name in enumerate(feature_names):
        rows.append({"feature": name, "gain": float(score.get(f"f{idx}", 0.0))})
    df = pd.DataFrame(rows).sort_values("gain", ascending=False)
    ensure_dir(os.path.dirname(out_csv))
    df.to_csv(out_csv, index=False, encoding="utf-8-sig")


def main() -> None:
    ensure_dir(OUTPUT_ROOT_DIR)
    ensure_dir(ARTIFACT_DIR)

    bundle = build_drawdown_dataset_bundle()
    model, best_iteration, best_score = train_xgboost_model(bundle)

    model_path = os.path.join(ARTIFACT_DIR, "xgboost_model.json")
    model.save_model(model_path)
    save_feature_importance(model, bundle.summary["train_info"]["feature_names"], os.path.join(ARTIFACT_DIR, "feature_importance.csv"))

    training_summary = {
        "train_vs": TRAIN_INCLUDE_VS,
        "val_vs": VAL_INCLUDE_VS,
        "sample_total_train": int(bundle.X_train.shape[0]),
        "sample_total_val": int(bundle.X_val.shape[0]),
        "best_iteration": None if best_iteration is None else int(best_iteration),
        "best_score": None if best_score is None else float(best_score),
        "xgboost_params": XGB_PARAMS,
        "dataset_summary": bundle.summary,
        "model_path": model_path,
    }
    with open(os.path.join(ARTIFACT_DIR, "training_summary.json"), "w", encoding="utf-8") as f:
        json.dump(training_summary, f, ensure_ascii=False, indent=2)

    drawdown_dh = float(_DELTAH)
    ph_files = discover_phreatic_files_pred(PHREATIC_CSV_DIR)
    pr_dirs = discover_pressure_case_dirs_pred(PRESSURE_ROOT_DIR_PRED)
    keys = sorted(set(ph_files.keys()) & set(pr_dirs.keys()), key=lambda x: (x[0], x[1]))

    print(f"[INFO] Found phreatic files:           {len(ph_files)}")
    print(f"[INFO] Found pressure case dirs:       {len(pr_dirs)}")
    print(f"[INFO] Matched prediction cases (run): {len(keys)}  Cases={keys}")

    for direction, vk in keys:
        v_abs = float(vk)
        if any(abs(v_abs - float(v0)) <= 1e-6 for v0 in PRED_EXCLUDE_VS):
            continue
        PRESSURE_GRID_CACHE.clear()
        PHREATIC_CACHE.clear()
        v_tok = _format_v_token(v_abs)
        signed_v = -float(v_abs)

        case_out_dir = os.path.join(OUTPUT_ROOT_DIR, f"库水位下降{v_tok}md预测情况")
        out_pressure_dir = os.path.join(case_out_dir, "压力水头预测")
        out_phreatic_dir = os.path.join(case_out_dir, "浸润线预测")
        out_metrics_dir = os.path.join(case_out_dir, "metrics")
        out_fig_dir = os.path.join(case_out_dir, "figures")
        ensure_dir(out_pressure_dir)
        ensure_dir(out_phreatic_dir)
        ensure_dir(out_metrics_dir)
        ensure_dir(out_fig_dir)

        ph_path = ph_files[(direction, vk)]
        pr_dir = pr_dirs[(direction, vk)]
        true_ph_cache = build_phreatic_cache_from_table(ph_path)

        print("\n" + "=" * 80)
        print(f"[CASE] 库水位下降{v_tok}md")
        print(f"       signed_v    = {signed_v}")
        print(f"       phreatic_in = {ph_path}")
        print(f"       pressure_in = {pr_dir}")
        print(f"       out_dir     = {case_out_dir}")

        day_xlsx_list = list_day_excels_pred(pr_dir)
        original_days = [d for d, _ in day_xlsx_list]
        if str(DAY_CAP_MODE).strip().lower() == "drawdown_dh":
            day_max = _drawdown_max_day(v_abs, drawdown_dh)
            day_xlsx_list = [(d, fp) for d, fp in day_xlsx_list if int(d) <= int(day_max)]
            filtered_days = [d for d, _ in day_xlsx_list]
            print(f"[INFO] Drawdown day cap = floor({drawdown_dh:g}/{v_abs:g}) = {day_max}")
            print(f"[INFO] Days before truncation = {original_days[:12]}{'...' if len(original_days) > 12 else ''} (n={len(original_days)})")
            print(f"[INFO] Days after  truncation = {filtered_days[:12]}{'...' if len(filtered_days) > 12 else ''} (n={len(filtered_days)})")
        else:
            filtered_days = original_days
            print(f"[INFO] Drawdown day cap = disabled (DAY_CAP_MODE={DAY_CAP_MODE})")
            print(f"[INFO] Days from files      = {filtered_days[:12]}{'...' if len(filtered_days) > 12 else ''} (n={len(filtered_days)})")
        if not day_xlsx_list:
            print("[WARN] No valid days remain -> skip.")
            continue

        pressure_metrics = []
        for day, in_xlsx in day_xlsx_list:
            out_xlsx = os.path.join(out_pressure_dir, f"Day{day}_with_pred.xlsx")
            met = append_xgb_prediction_to_pressure_head_excel(
                model, in_xlsx=in_xlsx, out_xlsx=out_xlsx, day=int(day), v_val=float(signed_v)
            )
            pressure_metrics.append(met)
            msg = f"[PRESS] Day{day:>3d} -> {out_xlsx}"
            if "mae" in met:
                msg += f" | MAE={met['mae']:.4e} RMSE={met['rmse']:.4e} MAX={met['max_abs']:.4e} R2={met['r2']:.4f}"
            print(msg)

        if pressure_metrics:
            pd.DataFrame(pressure_metrics).to_csv(
                os.path.join(out_metrics_dir, f"pressure_metrics_drawdown_v{v_tok}.csv"),
                index=False,
                encoding="utf-8-sig",
            )

        xref_by_day, xref_global = read_xref_by_day_from_phreatic_file(ph_path)
        ph_rows = []
        days = [d for d, _ in day_xlsx_list]
        for day in days:
            x_ref = xref_global if xref_by_day is None or int(day) not in xref_by_day else xref_by_day[int(day)]
            out_ph_xlsx = os.path.join(out_phreatic_dir, f"PRED_phreatic_Day{int(day)}.xlsx")
            export_predicted_phreatic_to_excel_xgb(model, day=int(day), v_val=float(signed_v), x_ref=x_ref, out_path=out_ph_xlsx)
            print(f"[PHRE] Day{int(day):>3d} -> {out_ph_xlsx}")

            mphi = eval_phreatic_against_cache_xgb(model, true_ph_cache, day=int(day), v_val=float(signed_v), front_x_max=80.0)
            if mphi is not None:
                ph_rows.append({"day": int(day), **mphi})
                print(f"[PH]  Day{int(day):3d} MAE={mphi['mae']:.4e} RMSE={mphi['rmse']:.4e} MAX={mphi['max_abs']:.4e} R2={mphi['r2']:.4f} (n={mphi['n']})")
                out_ph_vs = os.path.join(out_phreatic_dir, f"Phreatic_Day{int(day)}_pred_vs_true.xlsx")
                mtab = export_phreatic_pred_vs_true_to_excel_xgb(model, true_ph_cache, day=int(day), v_val=float(signed_v), out_xlsx=out_ph_vs)
                if mtab is not None:
                    print(f"[PH-XLSX] Day{int(day)} -> {out_ph_vs} | MAX|Δz|={mtab['max_abs']:.3f} m at x={mtab['max_x']:.2f}")

            if bool(DRAW_FIGURES) and (int(day) % int(max(1, FIG_EVERY_N_DAYS)) == 0):
                true_line = true_ph_cache.get(int(day), None)
                fig_path = os.path.join(out_fig_dir, f"Day{int(day)}_psi_phreatic.png")
                plot_cloud_and_phreatic_xgb(model, day=int(day), v_val=float(signed_v), true_line=true_line, save_path=fig_path)
                print(f"[FIG ] Day{int(day):>3d} -> {fig_path}")

        if ph_rows:
            pd.DataFrame(ph_rows).to_csv(
                os.path.join(out_metrics_dir, f"phreatic_metrics_drawdown_v{v_tok}.csv"),
                index=False,
                encoding="utf-8-sig",
            )
            print(f"[METRICS] Phreatic metrics saved -> {out_metrics_dir}")

        print(f"[DONE] case 库水位下降{v_tok}md finished.")

    print("\n[DONE] 全部预测工况处理完毕。")


if __name__ == "__main__":
    main()
