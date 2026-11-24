# -*- coding: utf-8 -*-
"""
左边界条件检测（上升工况版，整数天评估）
======================================

只做左边界专项检测，按 4 个指标：

1) 淹没段 Dirichlet 误差
   |psi - (H-z)|

2) 未淹没段正压违规
   ReLU(psi)

3) 未淹没段内流违规
   ReLU(-q_n_out), 其中 q_n_out = K(psi) * psi_x
   （左边界外法向指向 -x 方向，q_n_out>0 表示向外流）

4) 未淹没段通量幅值（归一化）
   |q_n_out| / Ks

说明：
- 仍按 T_FRACS 遍历阶段，但实际评估时间改为“对应的整数天”。
- 输出热力图 + CSV 汇总 + 终端打印。

使用前只需要修改下方四个路径：
- MAIN_SCRIPT_PATH
- STEADY_CKPT
- BEST_CKPT
- OUTPUT_DIR
"""

from __future__ import annotations

from pathlib import Path as _PaperPath
_PAPER_ROOT = _PaperPath(__file__).resolve().parents[5]


import os
import math
import importlib.util
from typing import Dict, Tuple

import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

# =====================================================================
# ① 路径配置
# =====================================================================
MAIN_SCRIPT_PATH = str(_PAPER_ROOT / 'outputs/PINN/Components/Soft-IC/rise/physical_checks')
STEADY_CKPT      = str(_PAPER_ROOT / 'PINN/Steady/rise/steady.pt')
BEST_CKPT        = str(_PAPER_ROOT / 'outputs/PINN/Components/Soft-IC/rise/physical_checks')
OUTPUT_DIR       = str(_PAPER_ROOT / 'outputs/PINN/Components/Soft-IC/rise/physical_checks')

# =====================================================================
# ② 配置
# =====================================================================
V_LIST  = [0.8, 1.1, 2.7, 3.5, 4.5,4.7]
T_FRACS = [0.12, 0.25,0.50, 0.62, 0.75, 0.88, 1.00]
FORCE_ENDPOINT_RATE = 4.5
FORCE_ENDPOINT_DAY = 7.0

N_SUB = 2000   # 淹没段
N_EXP = 2000   # 未淹没段

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# =====================================================================
# ③ 导入主模块
# =====================================================================
if not os.path.exists(MAIN_SCRIPT_PATH):
    raise FileNotFoundError(f"找不到主训练代码: {MAIN_SCRIPT_PATH}")

_spec = importlib.util.spec_from_file_location("main_pinn", MAIN_SCRIPT_PATH)
_mod = importlib.util.module_from_spec(_spec)
assert _spec.loader is not None
_spec.loader.exec_module(_mod)

if os.path.exists(STEADY_CKPT):
    _ck = torch.load(STEADY_CKPT, map_location=_mod.device)
    _state = _ck.get('model_state', _ck) if isinstance(_ck, dict) else _ck
    _mod.STEADY_IC_MODEL.load_state_dict(_state)
    _mod.STEADY_IC_MODEL.eval()
    for _p in _mod.STEADY_IC_MODEL.parameters():
        _p.requires_grad = False
    print('[OK] 稳态模型加载成功')
else:
    print(f'[WARN] 稳态模型路径找不到: {STEADY_CKPT}')

device         = _mod.device
PINN_SpaceTime = _mod.PINN_SpaceTime
Tend_of_v      = _mod.Tend_of_v
make_leaf4     = _mod.make_leaf4
Hres_of_t_v    = _mod.Hres_of_t_v
z_bed          = _mod.z_bed
z_top          = _mod.z_top
get_grads      = _mod.get_grads
K_from_table   = _mod.K_from_table
VG             = _mod.VG
T_MAX          = float(_mod.T_MAX)
Ks0            = float(VG.get('Ks', 1.0))

os.makedirs(OUTPUT_DIR, exist_ok=True)

# =====================================================================
# ④ 加载模型
# =====================================================================
def load_model(ckpt_path: str):
    model = PINN_SpaceTime(
        width=128, depth=6, t0=0.0, t1=T_MAX,
        g_mode='exp', g_tau=2.0, zero_init_last=True
    ).to(device)
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f'找不到权重: {ckpt_path}')
    ck = torch.load(ckpt_path, map_location=device)
    state = ck.get('model_state', ck.get('state_dict', ck)) if isinstance(ck, dict) else ck
    model.load_state_dict(state, strict=True)
    model.eval()
    print('[OK] 瞬态模型加载成功')
    return model

# =====================================================================
# ⑤ 时间：相对进度 -> 整数天
# =====================================================================
def frac_to_integer_day(frac: float, t_end: float):
    raw = float(frac) * float(t_end)
    day_int = int(round(raw))
    day_int = max(1, day_int)
    day_max = max(1, int(math.ceil(float(t_end))))
    day_int = min(day_int, day_max)
    return day_int, float(day_int)


def frac_to_integer_day_for_v(frac: float, t_end: float, v_val: float):
    if (
        abs(abs(float(v_val)) - float(FORCE_ENDPOINT_RATE)) <= 1e-9
        and abs(float(frac) - 1.0) <= 1e-9
    ):
        return int(round(FORCE_ENDPOINT_DAY)), float(FORCE_ENDPOINT_DAY)
    return frac_to_integer_day(frac, t_end)

# =====================================================================
# ⑥ 左边界 4 指标评估
# =====================================================================
def _summary(arr: np.ndarray):
    arr = np.asarray(arr, dtype=float).reshape(-1)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return np.nan, np.nan, np.nan
    return float(np.mean(arr)), float(np.percentile(arr, 95)), float(np.max(arr))


def eval_left_submerged_dirichlet(model, v_val: float, t_val: float, n: int = N_SUB):
    x = torch.zeros(n, 1, device=device)
    t = torch.full_like(x, float(t_val))
    v = torch.full_like(x, float(v_val))
    H = Hres_of_t_v(t, v)
    zb = z_bed(x)
    z_hi = torch.maximum(H, zb)
    span = torch.clamp(z_hi - zb, min=1e-12)
    z = zb + torch.rand(n, 1, device=device) * span

    x, z, t, v = make_leaf4(x, z, t, v, require_grad_v=False)
    with torch.enable_grad():
        psi = model(x, z, t, v)
    err = torch.abs(psi - (H - z)).detach().cpu().numpy().reshape(-1)
    return _summary(err)


def _sample_left_exposed_band(v_val: float, t_val: float, n: int = N_EXP):
    x = torch.zeros(n, 1, device=device)
    t = torch.full_like(x, float(t_val))
    v = torch.full_like(x, float(v_val))
    H = Hres_of_t_v(t, v)
    zb = z_bed(x)
    zt = z_top(x)
    z_lo = torch.maximum(H, zb)
    z_hi = zt
    valid = (z_hi > z_lo).view(-1)
    if int(valid.sum().item()) < max(16, n // 10):
        return None
    x = x[valid]
    t = t[valid]
    v = v[valid]
    z_lo = z_lo[valid]
    z_hi = z_hi[valid]
    z = z_lo + torch.rand_like(z_lo) * (z_hi - z_lo)
    return x, z, t, v


def eval_left_exposed_pressure_violation(model, v_val: float, t_val: float, n: int = N_EXP):
    pack = _sample_left_exposed_band(v_val, t_val, n=n)
    if pack is None:
        return np.nan, np.nan, np.nan
    x, z, t, v = pack
    x, z, t, v = make_leaf4(x, z, t, v, require_grad_v=False)
    with torch.enable_grad():
        psi = model(x, z, t, v)
    arr = torch.relu(psi).detach().cpu().numpy().reshape(-1)
    return _summary(arr)


def eval_left_exposed_inflow_violation(model, v_val: float, t_val: float, n: int = N_EXP):
    pack = _sample_left_exposed_band(v_val, t_val, n=n)
    if pack is None:
        return np.nan, np.nan, np.nan
    x, z, t, v = pack
    x, z, t, v = make_leaf4(x, z, t, v, require_grad_v=False)
    with torch.enable_grad():
        psi, px, pz, pt = get_grads(model, x, z, t, v, create_graph=True)
        K = K_from_table(psi)
        q_n_out = K * px   # 左边界外法向指向 -x
        metric = torch.relu(-q_n_out)
    arr = metric.detach().cpu().numpy().reshape(-1)
    return _summary(arr)


def eval_left_exposed_flux_mag(model, v_val: float, t_val: float, n: int = N_EXP):
    pack = _sample_left_exposed_band(v_val, t_val, n=n)
    if pack is None:
        return np.nan, np.nan, np.nan
    x, z, t, v = pack
    x, z, t, v = make_leaf4(x, z, t, v, require_grad_v=False)
    with torch.enable_grad():
        psi, px, pz, pt = get_grads(model, x, z, t, v, create_graph=True)
        K = K_from_table(psi)
        q_n_out = K * px
        metric = torch.abs(q_n_out) / (Ks0 + 1e-12)
    arr = metric.detach().cpu().numpy().reshape(-1)
    return _summary(arr)

# =====================================================================
# ⑦ 批量计算
# =====================================================================
METRIC_KEYS = ['sub_dirichlet', 'exp_pos', 'exp_inflow', 'exp_fluxmag']
METRIC_TITLES = {
    'sub_dirichlet': '左边界淹没段 |psi-(H-z)|',
    'exp_pos':       '左边界未淹没段 ReLU(psi)',
    'exp_inflow':    '左边界未淹没段 ReLU(-q_n_out)',
    'exp_fluxmag':   '左边界未淹没段 |q_n_out| / Ks',
}


def compute_boundary_matrices(model):
    nv = len(V_LIST)
    nt = len(T_FRACS)
    mean_mats = {k: np.full((nv, nt), np.nan) for k in METRIC_KEYS}
    p95_mats  = {k: np.full((nv, nt), np.nan) for k in METRIC_KEYS}
    max_mats  = {k: np.full((nv, nt), np.nan) for k in METRIC_KEYS}
    t_day_int = np.full((nv, nt), np.nan)

    total = nv * nt
    done = 0
    print('开始计算：左边界 4 指标（整数天评估）...')

    for i, v_val in enumerate(V_LIST):
        v_t = torch.tensor([[v_val]], dtype=torch.float32, device=device)
        t_end = float(Tend_of_v(v_t).item())

        for j, frac in enumerate(T_FRACS):
            day_int, t_val = frac_to_integer_day_for_v(frac, t_end, v_val)
            t_day_int[i, j] = day_int

            s1 = eval_left_submerged_dirichlet(model, v_val, t_val)
            s2 = eval_left_exposed_pressure_violation(model, v_val, t_val)
            s3 = eval_left_exposed_inflow_violation(model, v_val, t_val)
            s4 = eval_left_exposed_flux_mag(model, v_val, t_val)

            stats = {
                'sub_dirichlet': s1,
                'exp_pos': s2,
                'exp_inflow': s3,
                'exp_fluxmag': s4,
            }
            for key, (m, p, mx) in stats.items():
                mean_mats[key][i, j] = m
                p95_mats[key][i, j] = p
                max_mats[key][i, j] = mx

            done += 1
            print(
                f'[{done:>2d}/{total}] v={v_val:.1f} t/T={frac:.0%} day={day_int:>2d} | '
                f'sub={s1[0]:.3e} pos={s2[0]:.3e} inflow={s3[0]:.3e} flux={s4[0]:.3e}'
            )

    return mean_mats, p95_mats, max_mats, t_day_int

# =====================================================================
# ⑧ 绘图
# =====================================================================
def _plot_metric_grid(mats: dict, *, title: str, save_path: str):
    nv = len(V_LIST)
    nt = len(T_FRACS)
    v_labels = [f'v={v:.1f}' for v in V_LIST]
    t_labels = [f'{int(f*100)}%' for f in T_FRACS]

    fig, axes = plt.subplots(2, 2, figsize=(16, 10), constrained_layout=True)
    axes = axes.ravel()

    for ax, key in zip(axes, METRIC_KEYS):
        data = mats[key]
        finite_vals = data[np.isfinite(data) & (data > 0)]
        if finite_vals.size == 0:
            finite_vals = np.array([1e-8, 1e-7])
        vmin = max(float(np.min(finite_vals)), 1e-8)
        vmax = max(float(np.max(finite_vals)), vmin * 10.0)
        norm = mcolors.LogNorm(vmin=vmin, vmax=vmax)

        im = ax.imshow(data, aspect='auto', cmap='RdYlGn_r', norm=norm, origin='upper')

        for ii in range(nv):
            for jj in range(nt):
                val = data[ii, jj]
                txt = f'{val:.2e}' if np.isfinite(val) else 'nan'
                brightness = 0.5
                if np.isfinite(val) and val > 0:
                    brightness = (np.log10(val) - np.log10(vmin)) / (np.log10(vmax) - np.log10(vmin) + 1e-12)
                txt_color = 'white' if brightness > 0.55 else 'black'
                ax.text(jj, ii, txt, ha='center', va='center', fontsize=8, color=txt_color)

        ax.set_xticks(range(nt))
        ax.set_xticklabels(t_labels, fontsize=9)
        ax.set_yticks(range(nv))
        ax.set_yticklabels(v_labels, fontsize=9)
        ax.set_xlabel('t / T_end(v) （实际取最近整数天）', fontsize=10)
        ax.set_title(METRIC_TITLES[key], fontsize=10)
        cbar = fig.colorbar(im, ax=ax, shrink=0.82)
        cbar.set_label('metric', fontsize=9)

    fig.suptitle(title, fontsize=14)
    fig.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'[图] 保存: {save_path}')

# =====================================================================
# ⑨ CSV 与打印
# =====================================================================
def save_csv(mean_mats: dict, p95_mats: dict, max_mats: dict, t_day_int: np.ndarray, save_path: str):
    rows = []
    for i, v_val in enumerate(V_LIST):
        for j, frac in enumerate(T_FRACS):
            row = {'v': float(v_val), 't_frac': float(frac), 't_day_int': int(t_day_int[i, j])}
            for key in METRIC_KEYS:
                row[f'{key}_mean'] = mean_mats[key][i, j]
                row[f'{key}_p95'] = p95_mats[key][i, j]
                row[f'{key}_max'] = max_mats[key][i, j]
            rows.append(row)
    pd.DataFrame(rows).to_csv(save_path, index=False, encoding='utf-8-sig')
    print(f'[CSV] 保存: {save_path}')


def print_summary(mean_mats: dict, t_day_int: np.ndarray):
    print('\n' + '='*120)
    print('左边界 4 指标汇总（mean，实际评估时间取整数天）')
    print(f"{'v':>6} {'t/T':>6} {'day':>5} {'sub_dir':>12} {'exp_pos':>12} {'exp_inflow':>12} {'exp_flux':>12}")
    print('-'*120)
    for i, v_val in enumerate(V_LIST):
        for j, frac in enumerate(T_FRACS):
            print(
                f"{v_val:>6.1f} {frac:>5.0%} {int(t_day_int[i,j]):>5d} "
                f"{mean_mats['sub_dirichlet'][i,j]:>12.3e} "
                f"{mean_mats['exp_pos'][i,j]:>12.3e} "
                f"{mean_mats['exp_inflow'][i,j]:>12.3e} "
                f"{mean_mats['exp_fluxmag'][i,j]:>12.3e}"
            )
        print()

# =====================================================================
# ⑩ 主入口
# =====================================================================
if __name__ == '__main__':
    model = load_model(BEST_CKPT)
    mean_mats, p95_mats, max_mats, t_day_int = compute_boundary_matrices(model)
    _plot_metric_grid(mean_mats, title='左边界 4 指标热力图（mean，整数天评估）', save_path=os.path.join(OUTPUT_DIR, 'left_boundary_mean_heatmap_integer_day.png'))
    _plot_metric_grid(p95_mats,  title='左边界 4 指标热力图（p95，整数天评估）',  save_path=os.path.join(OUTPUT_DIR, 'left_boundary_p95_heatmap_integer_day.png'))
    save_csv(mean_mats, p95_mats, max_mats, t_day_int, os.path.join(OUTPUT_DIR, 'left_boundary_summary_integer_day.csv'))
    print_summary(mean_mats, t_day_int)
    print(f'\n[DONE] 所有结果已保存到: {OUTPUT_DIR}')
