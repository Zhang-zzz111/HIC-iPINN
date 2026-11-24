# -*- coding: utf-8 -*-
"""
PDE 残差区域化检测（上升工况版）
================================

目的：
1. 不只看左前缘 x<=20m 的 PDE 残差；
2. 重点检查左内侧“干燥舌”区域：
   - 核心带： z ∈ [H(t,v), H(t,v)+5m]
   - 次带  ： z ∈ [H(t,v)+5m, H(t,v)+10m]
3. 同时给出：全场 / 前缘 / 干燥舌核心带 / 干燥舌次带 的
   mean, p95, max |PDE residual|；
4. 输出热力图 + 对比曲线 + CSV 汇总。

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
# ① 路径配置（请改成你本机当前上升工况的路径）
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

# 区域定义
X_FRONT_MAX = 20.0   # 前缘区：x ∈ [0, 20]
X_DRY_MAX   = 40.0   # 干燥舌区：x ∈ [0, 40]

# 干燥舌核心带：z ∈ [H, H+5m]
DRY1_DZ_LOW  = 0.0
DRY1_DZ_HIGH = 5.0

# 干燥舌次带：z ∈ [H+5m, H+10m]
DRY2_DZ_LOW  = 5.0
DRY2_DZ_HIGH = 10.0

# 避免紧贴 bed / top 边界采样
BED_MARGIN = 1.0
TOP_MARGIN = 1.0

# 每个格子的采样点数
N_GLOBAL = 3000
N_FRONT  = 2000
N_DRY1   = 2500
N_DRY2   = 2500

# 作图字体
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

# 主模块对象

device         = _mod.device
PINN_SpaceTime = _mod.PINN_SpaceTime
pde_residual   = _mod.pde_residual
Tend_of_v      = _mod.Tend_of_v
make_leaf4     = _mod.make_leaf4
Hres_of_t_v    = _mod.Hres_of_t_v
z_bed          = _mod.z_bed
z_top          = _mod.z_top
DOMAIN_L       = float(_mod.DOMAIN_L)
T_MAX          = float(_mod.T_MAX)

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
# ⑤ 时间：把相对进度映射成整数天
# =====================================================================
def frac_to_integer_day(frac: float, t_end: float):
    """将相对进度 frac*t_end 映射为整数天。
    采用 round 取最近整数天，并限制最小为 1 天；
    上限采用 ceil(t_end)，这样终点状态不会被截掉。
    返回：(day_int, t_eval_float)
    """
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
# ⑥ 区域化 PDE 残差评估
# =====================================================================
def _region_abs_residual(model, x: torch.Tensor, z: torch.Tensor,
                         t: torch.Tensor, v: torch.Tensor) -> np.ndarray:
    x, z, t, v = make_leaf4(x, z, t, v, require_grad_v=False)
    with torch.enable_grad():
        res = pde_residual(model, x, z, t, v)
    return np.abs(res.detach().cpu().numpy().reshape(-1))


def eval_pde_global(model, v_val: float, t_val: float, n: int = N_GLOBAL) -> Tuple[float, float, float]:
    x = torch.rand(n, 1, device=device) * DOMAIN_L
    zb = z_bed(x)
    zt = z_top(x)
    z = zb + torch.rand(n, 1, device=device) * (zt - zb)
    t = torch.full_like(x, float(t_val))
    v = torch.full_like(x, float(v_val))
    res_np = _region_abs_residual(model, x, z, t, v)
    return float(np.mean(res_np)), float(np.percentile(res_np, 95)), float(np.max(res_np))


def eval_pde_front(model, v_val: float, t_val: float, n: int = N_FRONT,
                   x_max: float = X_FRONT_MAX) -> Tuple[float, float, float]:
    x = torch.rand(n, 1, device=device) * float(x_max)
    zb = z_bed(x)
    zt = z_top(x)
    z = zb + torch.rand(n, 1, device=device) * (zt - zb)
    t = torch.full_like(x, float(t_val))
    v = torch.full_like(x, float(v_val))
    res_np = _region_abs_residual(model, x, z, t, v)
    return float(np.mean(res_np)), float(np.percentile(res_np, 95)), float(np.max(res_np))


def eval_pde_dry_band(model, v_val: float, t_val: float, *, n: int,
                      x_max: float, dz_low: float, dz_high: float) -> Tuple[float, float, float]:
    """
    干燥舌带区：
      x ∈ [0, x_max]
      z ∈ [H(t,v)+dz_low, H(t,v)+dz_high]
    """
    x = torch.rand(n, 1, device=device) * float(x_max)
    t = torch.full_like(x, float(t_val))
    v = torch.full_like(x, float(v_val))

    zb = z_bed(x)
    zt = z_top(x)

    with torch.no_grad():
        H = Hres_of_t_v(t, v)

    z_lo = torch.maximum(H + float(dz_low), zb + float(BED_MARGIN))
    z_hi = torch.minimum(H + float(dz_high), zt - float(TOP_MARGIN))

    valid = (z_hi > z_lo).view(-1)
    if int(valid.sum().item()) < max(32, n // 10):
        return float('nan'), float('nan'), float('nan')

    x = x[valid]
    z_lo = z_lo[valid]
    z_hi = z_hi[valid]
    t = t[valid]
    v = v[valid]

    z = z_lo + torch.rand_like(z_lo) * (z_hi - z_lo)
    res_np = _region_abs_residual(model, x, z, t, v)
    return float(np.mean(res_np)), float(np.percentile(res_np, 95)), float(np.max(res_np))

# =====================================================================
# ⑦ 批量计算矩阵
# =====================================================================
def compute_region_matrices(model) -> Dict[str, np.ndarray]:
    nv = len(V_LIST)
    nt = len(T_FRACS)
    mats: Dict[str, np.ndarray] = {
        'global_mean': np.full((nv, nt), np.nan),
        'global_p95':  np.full((nv, nt), np.nan),
        'global_max':  np.full((nv, nt), np.nan),
        'front_mean':  np.full((nv, nt), np.nan),
        'front_p95':   np.full((nv, nt), np.nan),
        'front_max':   np.full((nv, nt), np.nan),
        'dry1_mean':   np.full((nv, nt), np.nan),
        'dry1_p95':    np.full((nv, nt), np.nan),
        'dry1_max':    np.full((nv, nt), np.nan),
        'dry2_mean':   np.full((nv, nt), np.nan),
        'dry2_p95':    np.full((nv, nt), np.nan),
        'dry2_max':    np.full((nv, nt), np.nan),
        't_day_int':   np.full((nv, nt), np.nan),
    }

    total = nv * nt
    done = 0
    print('开始计算：全场 / 前缘 / 干燥舌核心带 / 干燥舌次带 的 PDE 残差矩阵...')

    for i, v_val in enumerate(V_LIST):
        v_t = torch.tensor([[v_val]], dtype=torch.float32, device=device)
        t_end = float(Tend_of_v(v_t).item())

        for j, frac in enumerate(T_FRACS):
            day_int, t_val = frac_to_integer_day_for_v(frac, t_end, v_val)

            gm, gp, gx = eval_pde_global(model, v_val, t_val, n=N_GLOBAL)
            fm, fp, fx = eval_pde_front(model, v_val, t_val, n=N_FRONT, x_max=X_FRONT_MAX)
            d1m, d1p, d1x = eval_pde_dry_band(
                model, v_val, t_val, n=N_DRY1, x_max=X_DRY_MAX,
                dz_low=DRY1_DZ_LOW, dz_high=DRY1_DZ_HIGH
            )
            d2m, d2p, d2x = eval_pde_dry_band(
                model, v_val, t_val, n=N_DRY2, x_max=X_DRY_MAX,
                dz_low=DRY2_DZ_LOW, dz_high=DRY2_DZ_HIGH
            )

            mats['global_mean'][i, j], mats['global_p95'][i, j], mats['global_max'][i, j] = gm, gp, gx
            mats['front_mean'][i, j],  mats['front_p95'][i, j],  mats['front_max'][i, j]  = fm, fp, fx
            mats['dry1_mean'][i, j],   mats['dry1_p95'][i, j],   mats['dry1_max'][i, j]   = d1m, d1p, d1x
            mats['dry2_mean'][i, j],   mats['dry2_p95'][i, j],   mats['dry2_max'][i, j]   = d2m, d2p, d2x
            mats['t_day_int'][i, j] = day_int

            done += 1
            print(
                f'[{done:>2d}/{total}] v={v_val:.1f}  t/T={frac:.0%}  day={day_int:>2d} | '
                f'global={gm:.3e}  front={fm:.3e}  dry1={d1m:.3e}  dry2={d2m:.3e}'
            )

    return mats

# =====================================================================
# ⑧ 绘图函数
# =====================================================================
def _plot_heatmap_grid(data_dict: Dict[str, np.ndarray], *, suffix: str, title: str, filename: str):
    labels = {
        'global': '全场',
        'front':  f'前缘区 x<= {X_FRONT_MAX:.0f}m',
        'dry1':   f'干燥舌核心带\n x<= {X_DRY_MAX:.0f}m, z∈[H,H+5m]',
        'dry2':   f'干燥舌次带\n x<= {X_DRY_MAX:.0f}m, z∈[H+5,H+10m]',
    }
    keys = ['global', 'front', 'dry1', 'dry2']

    vals = []
    for k in keys:
        arr = data_dict[f'{k}_{suffix}']
        arr = arr[np.isfinite(arr)]
        if arr.size > 0:
            vals.append(arr)
    if not vals:
        print(f'[WARN] 无法绘制 {suffix} 热图：没有有效数据')
        return

    allv = np.concatenate(vals)
    vmin = max(float(np.nanmin(allv)), 1e-12)
    vmax = max(float(np.nanmax(allv)), vmin * 1.0001)
    norm = mcolors.LogNorm(vmin=vmin, vmax=vmax)

    fig, axes = plt.subplots(
        2, 3, figsize=(17, 10),
        gridspec_kw={'width_ratios': [1.0, 1.0, 0.06], 'wspace': 0.22, 'hspace': 0.32}
    )
    fig.suptitle(title + '（实际评估时间取整数天）', fontsize=13)

    plot_axes = np.array([[axes[0, 0], axes[0, 1]],
                          [axes[1, 0], axes[1, 1]]], dtype=object)
    cax = axes[:, 2]
    # 合并最后一列作为统一 colorbar 轴
    for ax in cax[:-1]:
        ax.remove()
    cax = axes[1, 2]

    t_labels = [f'{int(f*100)}%' for f in T_FRACS]
    v_labels = [f'v={v:.1f}' for v in V_LIST]

    for ax, k in zip(plot_axes.ravel(), keys):
        arr = data_dict[f'{k}_{suffix}']
        show = np.where(np.isfinite(arr), arr, np.nan)
        im = ax.imshow(show, aspect='auto', cmap='RdYlGn_r', norm=norm, origin='upper')

        for i in range(show.shape[0]):
            for j in range(show.shape[1]):
                val = show[i, j]
                if not np.isfinite(val):
                    txt = 'nan'
                    color = 'black'
                else:
                    brightness = (np.log10(val + 1e-12) - np.log10(vmin)) / (np.log10(vmax) - np.log10(vmin) + 1e-12)
                    color = 'white' if brightness > 0.55 else 'black'
                    txt = f'{val:.2e}'
                ax.text(j, i, txt, ha='center', va='center', fontsize=8, color=color)

        ax.set_xticks(range(len(T_FRACS)))
        ax.set_xticklabels(t_labels, fontsize=9)
        ax.set_yticks(range(len(V_LIST)))
        ax.set_yticklabels(v_labels, fontsize=9)
        ax.set_xlabel('t / T_end(v) （实际取最近整数天）', fontsize=10)
        ax.set_title(labels[k], fontsize=10)

    cbar = fig.colorbar(im, cax=cax)
    cbar.set_label('|PDE residual|', fontsize=10)

    fig.subplots_adjust(left=0.06, right=0.92, bottom=0.07, top=0.93)
    save_path = os.path.join(OUTPUT_DIR, filename)
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f'[图] 保存: {save_path}')


def plot_mean_heatmap(data_dict: Dict[str, np.ndarray]):
    _plot_heatmap_grid(
        data_dict,
        suffix='mean',
        title='Mean |PDE residual| 热力图（全场 / 前缘 / 干燥舌核心带 / 干燥舌次带）',
        filename='pde_region_mean_heatmap_integer_day.png'
    )


def plot_p95_heatmap(data_dict: Dict[str, np.ndarray]):
    _plot_heatmap_grid(
        data_dict,
        suffix='p95',
        title='P95 |PDE residual| 热力图（全场 / 前缘 / 干燥舌核心带 / 干燥舌次带）',
        filename='pde_region_p95_heatmap_integer_day.png'
    )


def plot_region_curves(data_dict: Dict[str, np.ndarray]):
    x_idx = range(len(T_FRACS))
    t_labels = [f'{int(f*100)}%' for f in T_FRACS]
    colors = {'global': '#1f77b4', 'front': '#ff7f0e', 'dry1': '#d62728', 'dry2': '#9467bd'}
    names = {'global': '全场', 'front': '前缘区', 'dry1': '干燥舌核心带', 'dry2': '干燥舌次带'}

    fig, axes = plt.subplots(len(V_LIST), 1, figsize=(11, 3.2 * len(V_LIST)), sharex=True)
    if len(V_LIST) == 1:
        axes = [axes]

    fig.suptitle('各工况下不同区域 Mean |PDE residual| 对比曲线（实际评估时间取整数天）', fontsize=13)

    for ax, i, v_val in zip(axes, range(len(V_LIST)), V_LIST):
        for k in ['global', 'front', 'dry1', 'dry2']:
            ax.plot(x_idx, data_dict[f'{k}_mean'][i], color=colors[k], linewidth=2,
                    marker='o', markersize=4, label=names[k])
        ax.set_yscale('log')
        ax.set_ylabel(f'v={v_val:.1f}\nmean', fontsize=10)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8, ncol=4, loc='upper left')

    axes[-1].set_xticks(list(x_idx))
    axes[-1].set_xticklabels(t_labels, fontsize=9)
    axes[-1].set_xlabel('t / T_end(v) （实际取最近整数天）', fontsize=10)

    fig.subplots_adjust(left=0.09, right=0.97, bottom=0.06, top=0.95, hspace=0.35)
    save_path = os.path.join(OUTPUT_DIR, 'pde_region_mean_curves_integer_day.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f'[图] 保存: {save_path}')

# =====================================================================
# ⑨ 保存 CSV
# =====================================================================
def save_csv(data_dict: Dict[str, np.ndarray]):
    rows = []
    for i, v_val in enumerate(V_LIST):
        for j, frac in enumerate(T_FRACS):
            row = {
                'v': v_val,
                't_frac': frac,
                't_day_int': int(data_dict['t_day_int'][i, j]),
                'global_mean': data_dict['global_mean'][i, j],
                'global_p95': data_dict['global_p95'][i, j],
                'global_max': data_dict['global_max'][i, j],
                'front_mean': data_dict['front_mean'][i, j],
                'front_p95': data_dict['front_p95'][i, j],
                'front_max': data_dict['front_max'][i, j],
                'dry1_mean': data_dict['dry1_mean'][i, j],
                'dry1_p95': data_dict['dry1_p95'][i, j],
                'dry1_max': data_dict['dry1_max'][i, j],
                'dry2_mean': data_dict['dry2_mean'][i, j],
                'dry2_p95': data_dict['dry2_p95'][i, j],
                'dry2_max': data_dict['dry2_max'][i, j],
            }
            rows.append(row)
    df = pd.DataFrame(rows)
    save_path = os.path.join(OUTPUT_DIR, 'pde_region_summary_integer_day.csv')
    df.to_csv(save_path, index=False, encoding='utf-8-sig')
    print(f'[CSV] 保存: {save_path}')

# =====================================================================
# ⑩ 控制台汇总打印
# =====================================================================
def print_summary(data_dict: Dict[str, np.ndarray]):
    print('\n' + '=' * 95)
    print('PDE 残差区域化汇总（mean，实际评估时间取整数天）')
    print(f"{'v':>6}  {'t/T':>6}  {'day':>5}  {'global':>12}  {'front':>12}  {'dry1':>12}  {'dry2':>12}")
    print('-' * 110)
    for i, v_val in enumerate(V_LIST):
        for j, frac in enumerate(T_FRACS):
            print(
                f"{v_val:>6.1f}  {frac:>5.0%}  {int(data_dict['t_day_int'][i,j]):>5d}  "
                f"{data_dict['global_mean'][i,j]:>12.3e}  "
                f"{data_dict['front_mean'][i,j]:>12.3e}  "
                f"{data_dict['dry1_mean'][i,j]:>12.3e}  "
                f"{data_dict['dry2_mean'][i,j]:>12.3e}"
            )
        print()

# =====================================================================
# ⑪ 主入口
# =====================================================================
if __name__ == '__main__':
    model = load_model(BEST_CKPT)
    mats = compute_region_matrices(model)
    plot_mean_heatmap(mats)
    plot_p95_heatmap(mats)
    plot_region_curves(mats)
    save_csv(mats)
    print_summary(mats)
    print(f'\n[DONE] 所有结果已保存到: {OUTPUT_DIR}')
