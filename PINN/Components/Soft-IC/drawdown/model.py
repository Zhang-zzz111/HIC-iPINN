# -*- coding: utf-8 -*-
# Auto-compact version (no blank lines).
from __future__ import annotations

from pathlib import Path as _PaperPath
_PAPER_ROOT = _PaperPath(__file__).resolve().parents[4]

import math
import copy
import re
import os
import sys
import glob
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import grad
from torch.optim import Adam
import matplotlib.pyplot as plt
from typing import Optional, Union, Tuple, List, Dict

PHREATIC_SEEPFACE_CACHE = None
SEED = 2025
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print('Using device:', device)
torch.set_default_dtype(torch.float32)
torch.backends.cudnn.benchmark = True
theta_deg = 2.3
theta_rad = theta_deg * math.pi / 180.0
tan_theta = math.tan(theta_rad)
DOMAIN_L = 400.0
Z_TOP = 220.0
Z0_BED = 120.0
H_START = 175.0
DRAWDOWN_DH = 30.0
H_END = float(H_START) - float(DRAWDOWN_DH)
if H_END < float(Z0_BED):
    raise ValueError(f"H_END={H_END} < Z0_BED={float(Z0_BED)}. Drawdown too large for this geometry.")
H2 = 195.0
# =====================================================================
# 多工况（Parametric）全局变量
# =====================================================================
T_MAX = 30.0
V_MIN = -4.5  # 最快下降速率 (m/d)
V_MAX = -1.0  # 最慢下降速率 (m/d) —— 本次只训练 1.0~5.0m/d（即 v∈[-5,-1]）

SEEPFACE_DIR_START_TCAP_FRAC = 0.60  # start seepage-face Dirichlet ramp when t_cap >= frac*T_MAX


# 【兼容补丁】用于画图和测试时，默认假装当前是在算哪个工况

def Hres_of_t_v(t: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """真实的多工况动态库水位计算"""
    H = float(H_START) + v * t
    return torch.clamp(H, min=float(H_END), max=float(H_START))


def Hres_of_t(t: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """动态库水位：兼容旧名字，但必须显式传入工况 v (m/d)."""
    return Hres_of_t_v(t, v)


# =======================
# Time scaling helpers (per-scenario timeline)
# =======================
_DELTAH = float(H_START) - float(H_END)


def Tend_of_v(v: torch.Tensor) -> torch.Tensor:
    """End time (days) for a drawdown scenario v<0 to reach H_END from H_START.

    Uses physical drawdown distance (H_START - H_END) and |v|.
    """
    vv = torch.abs(v.to(device=device, dtype=torch.float32))
    return torch.clamp(torch.full_like(vv, _DELTAH) / (vv + 1e-12), min=1e-6)


def _mlp2_steady(width: int, depth: int) -> nn.Module:
    layers = [nn.Linear(2, width), nn.Tanh()]
    for _ in range(max(0, depth - 2)):
        layers += [nn.Linear(width, width), nn.Tanh()]
    layers += [nn.Linear(width, 1)]
    return nn.Sequential(*layers)


class SteadyRichardsPINN(nn.Module):
    def __init__(self, width: int = 128, depth: int = 6):
        super().__init__()
        self.net = _mlp2_steady(width, depth)
        self.register_buffer("x0", torch.tensor(0.0))
        self.register_buffer("x1", torch.tensor(float(DOMAIN_L)))
        self.register_buffer("z0", torch.tensor(float(Z0_BED)))
        self.register_buffer("z1", torch.tensor(float(Z_TOP)))

    def forward(self, x: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        xs = 2.0 * (x - self.x0) / (self.x1 - self.x0 + 1e-12) - 1.0
        zs = 2.0 * (z - self.z0) / (self.z1 - self.z0 + 1e-12) - 1.0
        N = self.net(torch.cat([xs, zs], dim=1))
        delta = PSI_RANGE * torch.tanh(N)  # PSI_RANGE = 80.0
        fac_right = (self.x1 - x) / (self.x1 - self.x0 + 1e-12)
        psi = (float(H2) - z) + fac_right * delta
        return torch.clamp(psi, -CLAMP_BC, CLAMP_BC)


# =====================================================================
# =====================================================================
# [新增] 2. 全局加载并冻结预训练的初始场模型
# =====================================================================
STEADY_IC_MODEL = SteadyRichardsPINN(width=128, depth=6).to(device)

# ！！！请确保这里的路径指向你上一步训练好的初始场模型！！！
STEADY_CKPT_PATH = str(_PAPER_ROOT / "PINN/Steady/drawdown/steady.pt")

if os.path.exists(STEADY_CKPT_PATH):
    ckpt = torch.load(STEADY_CKPT_PATH, map_location=device)
    # 处理字典形式的权重保存
    state_dict = ckpt.get("model_state", ckpt)
    STEADY_IC_MODEL.load_state_dict(state_dict)
    print(f"[INFO] ✅ 成功加载预训练的高精度稳态初始场模型: {STEADY_CKPT_PATH}")
else:
    print(f"[WARN] ❌ 未找到初始场模型 {STEADY_CKPT_PATH}，这会导致结果异常！")

# 必须执行：进入评估模式并冻结权重参数，使其在瞬态训练时不被破坏
STEADY_IC_MODEL.eval()
for param in STEADY_IC_MODEL.parameters():
    param.requires_grad = False


# =====================================================================
def z_top(x: torch.Tensor) -> torch.Tensor:
    return torch.full_like(x, float(Z_TOP))


def z_bed(x: torch.Tensor) -> torch.Tensor:
    return torch.full_like(x, float(Z0_BED)) + x * tan_theta


def bed_dzdx_fn(x: torch.Tensor) -> torch.Tensor:
    return torch.full_like(x, float(tan_theta))


KPA_PER_M = 9.80665
SOFTPLUS_BETA_SUC = 5.0
SAT_BLEND_K = 30.0
VG = {'theta_s': 0.45, 'theta_r': 0.08, 'a_kpa': 10.0, 'n': 2.0, 'm': 0.5, 'Ks': 0.58}
Ss = 1e-06
M_FLOOR = 1e-10

# GeoStudio unsaturated hydraulic conductivity table (suction in kPa, conductivity in m/day)
_GEO_K_TABLE_SUCTION_KPA = torch.tensor([
    0.01, 0.01168335485443292, 0.01365007806546014, 0.01594787058294821, 0.01832980710832436,
    0.0186324631193156, 0.02176896784350983, 0.0254334576130465, 0.02971481104684008,
    0.03359818286283781, 0.03471686818926562, 0.04056094904897643, 0.04738879609717654,
    0.05536601209276798, 0.06158482110660264, 0.06468607661546327, 0.07557503872394929,
    0.08829699955494091, 0.1031605178382081, 0.1128837891684689, 0.1205260936870843,
    0.1408149121764833, 0.1645190587753662, 0.1922134543989911, 0.2069138081114789,
    0.2245697995539774, 0.2623728657777992, 0.3065395295056528, 0.3581410100125454,
    0.379269019073225, 0.4184288507901582, 0.4888652745113985, 0.5711586478126433,
    0.667304916057319, 0.6951927961775606, 0.7796360130405237, 0.9108764197647733,
    1.064209244064725, 1.243353423777599, 1.274274985703134, 1.452653925946781,
    1.697187129752137, 1.982883949127071, 2.31667368128109, 2.335721469090121,
    2.706652070033242, 3.16227766016838, 3.694601205199303, 4.281332398719392,
    4.3165336925959, 5.043159487171359, 5.892102187612301, 6.883952069645503,
    7.847599703514606, 8.042765483057636, 9.3966483149547, 10.9784376705925,
    12.82649830528061, 14.38449888287663, 14.98565312403759, 17.50827031735725,
    20.45553350050197, 23.8989256623105, 26.36650898730358, 27.9219629152487,
    32.6222200971167, 38.11369735340277, 44.52958509942656, 48.32930238571752,
    52.02549442372693, 60.78323128297236, 71.01520602780343, 82.96958520834915,
    88.58667904100823, 96.93631061142523, 113.2541315152813, 132.3188207223646,
    154.5927736419478, 162.3776739188721, 180.6162232389902, 211.0203428568597,
    246.5425547100791, 288.0444153396298, 297.6351441631319, 336.5325118250557,
    393.182875570577, 459.3695057977398, 536.6976945540476, 545.5594781168514,
    627.0429615030992, 732.596542821523, 855.9185374914619, 999.8327775919732, 1000.0
], dtype=torch.float32, device=device)
_GEO_K_TABLE_MPD = torch.tensor([
    0.58, 0.5799896022928291, 0.5799778974722191, 0.5799635783497507, 0.579947481471134,
    0.5799453378280903, 0.5799217945970432, 0.5798913498884052, 0.5798523658585276,
    0.579814481799648, 0.5798032009023089, 0.5797413703910291, 0.5796625631546635,
    0.579562232547668, 0.5794788425325278, 0.579435800206402, 0.5792761694202501,
    0.5790721549297521, 0.5788122203859244, 0.5786316520964738, 0.5784846473116461,
    0.5780702918891782, 0.577540922107153, 0.5768679059778707, 0.5764907870368577,
    0.5760217084043732, 0.5749500649101116, 0.5735798694283837, 0.571838303700675,
    0.571088817231437, 0.5696491897413841, 0.5668738688240405, 0.5633325489143005,
    0.5588518654195642, 0.5574958649433747, 0.553246355308048, 0.546145279873398,
    0.5371042520998622, 0.5257290811878772, 0.5236971185799785, 0.5116140097543075,
    0.493949716415689, 0.4719438011837005, 0.4451147286449981, 0.4435653365251026,
    0.4130771593325395, 0.3747566585104563, 0.3299072097124523, 0.2824585790570067,
    0.2797201523843138, 0.2265946170758913, 0.1736130183051947, 0.1244929000399001,
    0.0886817915886285, 0.08267310737799719, 0.05054071380128784, 0.0285978258564113,
    0.01508560581620406, 0.009041096154730486, 0.007472382944318965, 0.003504945615062756,
    0.001573557089923462, 0.0006836366274128235, 0.0003989915315450969, 0.0002905647944873076,
    0.0001217545310147871, 5.046005922484531e-05, 2.074337069068692e-05, 1.296251919700583e-05,
    8.482271142822541e-06, 3.456658472503471e-06, 1.404981126710961e-06, 5.700201820094081e-07,
    3.897387874874723e-07, 2.310164073639231e-07, 9.356436152839615e-08, 3.787541506930284e-08,
    1.532655330530278e-08, 1.151710407995889e-08, 6.200550567094165e-09, 2.508115440940197e-09,
    1.014409676701206e-09, 4.102463123547171e-10, 3.390544953084058e-10, 1.659040960592626e-10,
    6.708993879958352e-11, 2.712989839950748e-11, 1.097064145118997e-11, 9.97333832457485e-12,
    4.436202576678797e-12, 1.793856097256142e-12, 7.253736155575606e-13, 2.936010184010311e-13,
    2.9331540266711e-13
], dtype=torch.float32, device=device)
_GEO_K_TABLE_LOG_MPD = torch.log(torch.clamp(_GEO_K_TABLE_MPD, min=1e-30))


# -------------------------------------------------------------------
# [修改] 使用与稳态完全一致的解析平滑 VG-Mualem 模型，保证绝对的数值连续性
# -------------------------------------------------------------------
def vg_K_mualem(psi: torch.Tensor,
                Ks: float = VG['Ks'],
                a_kpa: float = VG['a_kpa'],
                n: float = VG['n'],
                m: float = VG['m'],
                sat_blend_k: float = SAT_BLEND_K,
                beta_suc: float = SOFTPLUS_BETA_SUC,
                eps_pow: float = 1e-12) -> torch.Tensor:
    suction_m = F.softplus(-psi, beta=float(beta_suc))
    suction_kpa = suction_m * float(KPA_PER_M)

    Y = suction_kpa / float(a_kpa)
    X = Y.pow(float(n)) + float(eps_pow)
    Se_unsat = (1.0 + X).pow(-float(m))
    Se_unsat = torch.clamp(Se_unsat, 0.0, 1.0)

    Se_1m = Se_unsat.pow(1.0 / float(m))
    term = torch.clamp(1.0 - Se_1m, min=0.0)

    Se_sqrt = (Se_unsat + float(eps_pow)).pow(0.5)
    term_m = (term + float(eps_pow)).pow(float(m))

    Kr = Se_sqrt * (1.0 - term_m).pow(2)
    K_unsat = float(Ks) * Kr

    is_sat = torch.sigmoid(float(sat_blend_k) * psi)
    return float(Ks) * is_sat + (1.0 - is_sat) * K_unsat


# Restore original analytic smooth VG-Mualem K(psi).
def K_from_table(psi: torch.Tensor) -> torch.Tensor:
    return vg_K_mualem(psi)


def vg_storage_M(psi: torch.Tensor) -> torch.Tensor:
    a_kpa, n, m = (VG['a_kpa'], VG['n'], VG['m'])
    ts, tr = (VG['theta_s'], VG['theta_r'])
    beta_suc = SOFTPLUS_BETA_SUC
    suction_m = F.softplus(-psi, beta=beta_suc)
    dsuctionm_dpsi = -torch.sigmoid(-beta_suc * psi)
    suction_kpa = suction_m * KPA_PER_M
    dsuctionkpa_dpsi = dsuctionm_dpsi * KPA_PER_M
    Y = suction_kpa / a_kpa
    X = Y.pow(n) + 1e-12
    Se_unsat = (1.0 + X).pow(-m)
    dX_dpsi = n * Y.pow(n - 1.0) * (1.0 / a_kpa) * dsuctionkpa_dpsi
    dSe_dX = -m * (1.0 + X).pow(-m - 1.0)
    dSe_unsat_dpsi = dSe_dX * dX_dpsi
    ksat = SAT_BLEND_K
    is_sat = torch.sigmoid(ksat * psi)
    dis_sat_dpsi = ksat * is_sat * (1.0 - is_sat)
    Se = (1.0 - is_sat) * Se_unsat + is_sat
    Se = torch.clamp(Se, 0.0, 1.0)
    dSe_dpsi = (1.0 - is_sat) * dSe_unsat_dpsi + dis_sat_dpsi * (1.0 - Se_unsat)
    C = (ts - tr) * dSe_dpsi
    C = torch.clamp(C, min=1e-10)
    M = C + is_sat * Ss
    M = torch.clamp(M, min=M_FLOOR)
    return M


def curve_H_given_H1(x_tensor: torch.Tensor, H1_tensor: torch.Tensor) -> torch.Tensor:
    tan_t = torch.tensor(tan_theta, device=x_tensor.device, dtype=x_tensor.dtype)
    L_val = float(DOMAIN_L)
    H2_t = torch.tensor(float(H2), device=x_tensor.device, dtype=x_tensor.dtype)
    H1 = H1_tensor.to(device=x_tensor.device, dtype=x_tensor.dtype)
    C_t = (H1 + H2_t - L_val * tan_t) * (H2_t - H1) / L_val
    a = 1.0
    b = -x_tensor * tan_t
    c = H1 * x_tensor * tan_t - H1 ** 2 - C_t * x_tensor
    disc = torch.clamp(b ** 2 - 4 * a * c, min=1e-12)
    Hx = (-b + torch.sqrt(disc)) / (2 * a)
    return Hx


def psi_day0_analytic(x: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    H1 = torch.full_like(x, float(H_START))
    Hx = curve_H_given_H1(x, H1)
    return Hx - z


class AnalyticDay0(nn.Module):
    def forward(self, x, z, t):
        return psi_day0_analytic(x, z)


ACTIVE_ZONE = 50.0
BIAS_RATIO = 0.7
WT_BAND = 10.0
WT_RATIO = 0.5
LEFT_BAND = 20.0       # 【修改】从 12m 扩大到 20m，确保渗流面全段都在加密采样带内
LEFT_BAND_RATIO = 0.8

# Bed-hotspot sampling / bed outflow penalty
BED_HOT_XMIN = 0.0
BED_HOT_XMAX = 20.0
BED_HOT_RATIO = 0.65
BED_FAST_V_POWER = 2.0
BED_END_RATIO_MIN = 0.70
BED_BIAS_POWER_MIN = 2.0
# Fixed toe anchors and slow-case / mid-late bed emphasis
BED_TOE_ANCHORS = (6.0, 8.0, 10.0, 12.0)
BED_ANCHOR_RATIO = 0.18
BED_SLOW_MID_RATIO = 0.35
BED_SLOW_V_ABS_MAX = 2.0
BED_SLOW_S_MIN = 0.45
BED_SLOW_S_MAX = 0.80
# Small two-sided stabilizer to avoid bed loss jumping to exact zero on unlucky batches.
BED_STAB_W = 0.05


def get_biased_x(n, ratio=BIAS_RATIO, active_zone=ACTIVE_ZONE, total_len=DOMAIN_L):
    n = int(n)
    L = float(total_len)
    az = float(active_zone)
    if 2 * az >= L:
        return torch.rand(n, 1, device=device) * L
    n_bias = int(n * ratio)
    n_mid = n - n_bias
    n_left = n_bias // 2
    n_right = n_bias - n_left
    x_left = torch.rand(n_left, 1, device=device) * az
    x_right = L - az + torch.rand(n_right, 1, device=device) * az
    x_mid = az + torch.rand(n_mid, 1, device=device) * (L - 2 * az)
    x = torch.cat([x_left, x_mid, x_right], dim=0)
    idx = torch.randperm(n, device=device)
    return x[idx]


def sample_t_day(n: int, t0: float, t1: float, end_ratio: float = 0.8, bias_power: float = 1.0):
    n = int(n)
    t0, t1 = (float(t0), float(t1))
    if t1 <= t0:
        return torch.full((n, 1), t0, device=device)
    n_end = int(n * end_ratio)
    n_rand = n - n_end
    t_end = torch.full((n_end, 1), t1, device=device)
    u = torch.rand(n_rand, 1, device=device)
    u = u.pow(float(bias_power))
    t_rand = t0 + u * (t1 - t0)
    t = torch.cat([t_end, t_rand], dim=0)
    idx = torch.randperm(n, device=device)
    return t[idx]


def make_leaf(x, z, t):
    x = x.detach().requires_grad_(True)
    z = z.detach().requires_grad_(True)
    t = t.detach().requires_grad_(True)
    return (x, z, t)


def make_leaf4(x, z, t, v, require_grad_v: bool = True):
    x = x.detach().requires_grad_(True)
    z = z.detach().requires_grad_(True)
    t = t.detach().requires_grad_(True)
    v = v.detach().requires_grad_(True) if require_grad_v else v.detach()
    return (x, z, t, v)


def sample_t_day_given_v(n: int, t0: float, t1: float, v: torch.Tensor, end_ratio: float = 0.8,
                         bias_power: float = 1.0):
    """Sample physical time t in [t0, min(t1, T_end(v))] with end-mass at scenario end.

    This avoids sampling beyond the fast-case duration (which would collapse to s=1 after normalization).
    """
    n = int(n)
    t0, t1 = (float(t0), float(t1))
    if n <= 0:
        return torch.zeros(0, 1, device=device)
    v = v.to(device=device, dtype=torch.float32)
    t_end = Tend_of_v(v)  # (n,1)
    t_hi = torch.minimum(torch.full_like(t_end, t1), t_end)
    t_lo = torch.full_like(t_end, t0)
    t_hi = torch.maximum(t_hi, t_lo)

    # base random samples
    u = torch.rand(n, 1, device=device).pow(float(bias_power))
    t = t_lo + u * (t_hi - t_lo)

    # put a fraction exactly at scenario end (or t1 if smaller)
    n_end = int(n * float(end_ratio))
    if n_end > 0:
        idx_end = torch.randperm(n, device=device)[:n_end]
        t[idx_end] = t_hi[idx_end]
    return t


def sample_interior_day_parametric(n, t0, t1, focus_line=None, end_ratio=0.8, bias_power=1.0, v=None,
                                   require_grad_v: bool = True):
    """Interior sampling for drawdown cases.

    When focus_line is not provided, do not use the analytic free-surface curve.
    Instead, place the focus points in a simple left near-shore box around the current
    reservoir level, which is easier to interpret and review.
    """

    n = int(n)
    if v is None:
        v = float(V_MIN) + torch.rand(n, 1, device=device) * (float(V_MAX) - float(V_MIN))
    else:
        v = v.to(device=device, dtype=torch.float32).view(n, 1)

    t = sample_t_day_given_v(n, t0, t1, v, end_ratio=end_ratio, bias_power=bias_power)

    n_focus = int(n * WT_RATIO)
    n_uni = n - n_focus

    # Uniform interior points
    x_u = get_biased_x(n_uni)
    zb_u = z_bed(x_u)
    zt_u = z_top(x_u)
    z_u = zb_u + torch.rand(n_uni, 1, device=device) * (zt_u - zb_u)

    t_f = t[:n_focus]
    v_f = v[:n_focus]

    if focus_line is not None:
        x_f = get_biased_x(n_focus)
        xk, zk = focus_line
        xk = xk.view(-1).to(device=device, dtype=torch.float32)
        zk = zk.view(-1).to(device=device, dtype=torch.float32)
        z_center = interp1d_torch(x_f, xk, zk)
        zb_f = z_bed(x_f)
        zt_f = z_top(x_f)
        z_f = z_center + (2.0 * torch.rand(n_focus, 1, device=device) - 1.0) * WT_BAND
        z_f = torch.max(torch.min(z_f, zt_f), zb_f)
    else:
        # Simple non-analytic focus box for drawdown: near the left bank and around
        # the current reservoir level.
        x_f = torch.rand(n_focus, 1, device=device) * 40.0
        H_f = Hres_of_t_v(t_f, v_f)
        zb_f = z_bed(x_f)
        zt_f = z_top(x_f)
        z_lo = torch.clamp(H_f - 2.0, min=zb_f, max=zt_f)
        z_hi = torch.clamp(H_f + 8.0, min=zb_f, max=zt_f)
        z_hi = torch.maximum(z_hi, z_lo)
        z_f = z_lo + torch.rand(n_focus, 1, device=device) * (z_hi - z_lo + 1e-12)

    # Assemble and shuffle
    x = torch.cat([x_u, x_f], dim=0)
    z = torch.cat([z_u, z_f], dim=0)
    t_full = torch.cat([t[n_focus:], t_f], dim=0) if n_uni > 0 else t_f
    v_full = torch.cat([v[n_focus:], v_f], dim=0) if n_uni > 0 else v_f

    idx = torch.randperm(n, device=device)
    x, z, t_full, v_full = (x[idx], z[idx], t_full[idx], v_full[idx])
    return make_leaf4(x, z, t_full, v_full, require_grad_v=require_grad_v)


def interp1d_torch(xq: torch.Tensor, xk: torch.Tensor, yk: torch.Tensor) -> torch.Tensor:
    xq_flat = xq.view(-1)
    xk_flat = xk.view(-1)
    yk_flat = yk.view(-1)
    xq_c = torch.clamp(xq_flat, xk_flat[0], xk_flat[-1])
    idx = torch.searchsorted(xk_flat, xq_c, right=False)
    idx = torch.clamp(idx, 1, xk_flat.numel() - 1)
    x0 = xk_flat[idx - 1]
    x1 = xk_flat[idx]
    y0 = yk_flat[idx - 1]
    y1 = yk_flat[idx]
    w = (xq_c - x0) / (x1 - x0 + 1e-12)
    yq = y0 + w * (y1 - y0)
    return yq.view_as(xq)


def sample_interior_day(n, t0, t1, focus_line=None, end_ratio=0.8, bias_power=1.0):
    n = int(n)
    t = sample_t_day(n, t0, t1, end_ratio=end_ratio, bias_power=bias_power)
    n_focus = int(n * WT_RATIO)
    n_uni = n - n_focus
    x_u = get_biased_x(n_uni)
    zb_u = z_bed(x_u)
    zt_u = z_top(x_u)
    z_u = zb_u + torch.rand(n_uni, 1, device=device) * (zt_u - zb_u)
    x_f = get_biased_x(n_focus)
    t_f = t[:n_focus]
    if focus_line is not None:
        xk, zk = focus_line
        xk = xk.view(-1).to(device=device, dtype=torch.float32)
        zk = zk.view(-1).to(device=device, dtype=torch.float32)
        z_center = interp1d_torch(x_f, xk, zk)
    else:
        # 当没有给 focus_line 时，不再依赖某个“默认工况水位”，改用几何中线做采样聚焦
        z_center = 0.5 * (z_bed(x_f) + z_top(x_f))
    zb_f = z_bed(x_f)
    zt_f = z_top(x_f)
    z_f = z_center + (2.0 * torch.rand(n_focus, 1, device=device) - 1.0) * WT_BAND
    z_f = torch.max(torch.min(z_f, zt_f), zb_f)
    x = torch.cat([x_u, x_f], dim=0)
    z = torch.cat([z_u, z_f], dim=0)
    t_full = torch.cat([t[n_focus:], t_f], dim=0) if n_uni > 0 else t_f
    idx = torch.randperm(n, device=device)
    x, z, t_full = (x[idx], z[idx], t_full[idx])
    return make_leaf(x, z, t_full)


def sample_boundary_day(n, kind, t0, t1, end_ratio=0.8, bias_power=1.0):
    n = int(n)
    if kind in ['bed', 'top']:
        x = get_biased_x(n)
    elif kind == 'left':
        x = torch.zeros(n, 1, device=device)
    elif kind == 'right':
        x = torch.full((n, 1), float(DOMAIN_L), device=device)
    else:
        raise ValueError(kind)
    t = sample_t_day(n, t0, t1, end_ratio=end_ratio, bias_power=bias_power)
    if kind == 'bed':
        z = z_bed(x)
    elif kind == 'top':
        z = z_top(x)
    else:
        zb = z_bed(x)
        zt = z_top(x)
        z = zb + torch.rand(n, 1, device=device) * (zt - zb)
    return make_leaf(x, z, t)


def sample_bed_boundary_hotspot_parametric(n, t0, t1, *, hotspot_ratio: float = BED_HOT_RATIO,
                                           hotspot_xmin: float = BED_HOT_XMIN,
                                           hotspot_xmax: float = BED_HOT_XMAX,
                                           fast_v_power: float = BED_FAST_V_POWER,
                                           end_ratio: float = BED_END_RATIO_MIN,
                                           bias_power: float = BED_BIAS_POWER_MIN,
                                           anchor_ratio: float = BED_ANCHOR_RATIO,
                                           toe_anchors: tuple[float, ...] = BED_TOE_ANCHORS,
                                           slow_mid_ratio: float = BED_SLOW_MID_RATIO,
                                           slow_v_abs_max: float = BED_SLOW_V_ABS_MAX,
                                           slow_s_min: float = BED_SLOW_S_MIN,
                                           slow_s_max: float = BED_SLOW_S_MAX):
    """Bed-only sampler with a fixed (t, v) per batch and extra x-focus near the toe hotspot.

    This sampler is tailored to the current leakage pattern:
      1) every batch contains fixed toe anchors around x≈8–10 m;
      2) extra random points are concentrated in the toe band [hotspot_xmin, hotspot_xmax];
      3) with some probability, sample slow scenarios in the mid-late stage, because the new
         model's weak cases shifted to slow/mid-late regimes.
    """
    n = int(n)
    n = max(1, n)

    # ---- choose a single (v, t) for the whole batch ----
    use_slow_mid = bool(torch.rand(1, device=device).item() < float(slow_mid_ratio))
    if use_slow_mid:
        # Bias toward slower drawdown cases: v in [max(V_MIN, -slow_v_abs_max), V_MAX].
        v_lo = max(float(V_MIN), -float(abs(slow_v_abs_max)))
        v_hi = float(V_MAX)
        u = torch.rand(1, 1, device=device)
        v0 = v_lo + (v_hi - v_lo) * u
        t_end = Tend_of_v(v0)
        s_lo = float(max(0.0, min(1.0, slow_s_min)))
        s_hi = float(max(s_lo + 1e-6, min(1.0, slow_s_max)))
        t_lo = torch.maximum(torch.full_like(t_end, float(t0)), s_lo * t_end)
        t_hi = torch.minimum(torch.full_like(t_end, float(t1)), s_hi * t_end)
        t_hi = torch.maximum(t_hi, t_lo)
        u_t = torch.rand(1, 1, device=device)
        t0_sample = t_lo + u_t * (t_hi - t_lo)
    else:
        # Original fast / late emphasis branch.
        u = torch.rand(1, 1, device=device).pow(float(max(fast_v_power, 1e-6)))
        v0 = float(V_MIN) + (float(V_MAX) - float(V_MIN)) * u
        t0_sample = sample_t_day_given_v(1, t0, t1, v0,
                                         end_ratio=max(float(end_ratio), float(BED_END_RATIO_MIN)),
                                         bias_power=max(float(bias_power), float(BED_BIAS_POWER_MIN)))

    # ---- allocate x-samples: fixed anchors + toe hotspot + global ----
    n_anchor = int(round(float(anchor_ratio) * n))
    n_anchor = max(0, min(n, n_anchor))
    n_hot = int(round(float(hotspot_ratio) * max(0, n - n_anchor)))
    n_hot = max(0, min(n - n_anchor, n_hot))
    n_glb = n - n_anchor - n_hot

    x_parts = []
    if n_anchor > 0:
        anchors = torch.tensor(list(toe_anchors), device=device, dtype=torch.float32).view(-1, 1)
        anchors = torch.clamp(anchors, 0.0, float(DOMAIN_L))
        rep = int(math.ceil(n_anchor / max(1, anchors.shape[0])))
        xa = anchors.repeat(rep, 1)[:n_anchor]
        x_parts.append(xa)
    if n_hot > 0:
        xh_lo = float(max(0.0, hotspot_xmin))
        xh_hi = float(min(float(DOMAIN_L), hotspot_xmax))
        if xh_hi <= xh_lo:
            x_parts.append(get_biased_x(n_hot))
        else:
            x_parts.append(xh_lo + torch.rand(n_hot, 1, device=device) * (xh_hi - xh_lo))
    if n_glb > 0:
        x_parts.append(get_biased_x(n_glb))

    x = torch.cat(x_parts, dim=0) if len(x_parts) > 1 else x_parts[0]
    idx = torch.randperm(n, device=device)
    x = x[idx]
    z = z_bed(x)
    t = t0_sample.expand(n, 1).clone()
    v = v0.expand(n, 1).clone()
    return make_leaf4(x, z, t, v, require_grad_v=True)


def sample_left_submerged_day(n, t0, t1, end_ratio=0.8, bias_power=1.0):
    n = int(n)
    x = torch.zeros(n, 1, device=device)
    t = sample_t_day(n, t0, t1, end_ratio=end_ratio, bias_power=bias_power)
    v = float(V_MIN) + torch.rand_like(t) * (float(V_MAX) - float(V_MIN))
    H = Hres_of_t_v(t, v)
    zb, zt = (z_bed(x), z_top(x))
    z_hi = torch.min(H, zt)
    z_hi = torch.max(z_hi, zb)
    z = zb + torch.rand(n, 1, device=device) * (z_hi - zb + 1e-12)
    return make_leaf(x, z, t)


def sample_left_exposed_day(n, t0, t1, end_ratio=0.8, bias_power=1.0):
    n = int(n)
    x = torch.zeros(n, 1, device=device)
    t = sample_t_day(n, t0, t1, end_ratio=end_ratio, bias_power=bias_power)
    v = float(V_MIN) + torch.rand_like(t) * (float(V_MAX) - float(V_MIN))
    H = Hres_of_t_v(t, v)
    zb, zt = (z_bed(x), z_top(x))
    zmin = torch.max(H, zb)
    n_band = int(n * LEFT_BAND_RATIO)
    n_uni = n - n_band
    z_band = H[:n_band] + torch.rand(n_band, 1, device=device) * LEFT_BAND
    z_uni = zmin[n_band:] + torch.rand(n_uni, 1, device=device) * (zt[n_band:] - zmin[n_band:] + 1e-12)
    z = torch.cat([z_band, z_uni], dim=0)
    eps = 0.001
    z = torch.max(z, H + eps)
    z = torch.max(z, zb)
    z = torch.min(z, zt)
    idx = torch.randperm(n, device=device)
    x, z, t = (x[idx], z[idx], t[idx])
    return make_leaf(x, z, t)


def end_weight(t, t0, t1, power=2.0):
    if t1 <= t0:
        return torch.ones_like(t)
    s = (t - float(t0)) / (float(t1) - float(t0) + 1e-12)
    s = torch.clamp(s, 0.0, 1.0)
    return s.pow(power)


def end_weight_parametric(t: torch.Tensor, t0: float, t1: float, v: torch.Tensor, power: float = 2.0, mid_w: float = 0.4) -> torch.Tensor:
    """Causal/end-of-window weight for parametric cases, with mid-time bell compensation.

    The original end_weight(t,t0,t1) assumes every sample shares the same t1.
    In the parametric setting, each sample has its own effective horizon t_hi=min(t1, Tend(v)).
    If we keep using the global t1, fast-drawdown samples (large |v|) get systematically down-weighted
    once t_cap grows beyond their Tend(v). This function fixes that by using per-sample t_hi.

    [MODIFIED] Added mid-time bell term to compensate for under-weighting of mid-period samples.
    The bell peaks at s=0.5 (mid-scenario) with magnitude mid_w, and vanishes at s=0 and s=1.
    Final weight = s^power + mid_w * 4*s*(1-s)

    Example weights with power=2.0, mid_w=0.4 for v=-4.8 m/d (T_end≈6.25d):
        Day 1 (s=0.16): old=0.026  new=0.240
        Day 3 (s=0.48): old=0.230  new=0.611
        Day 4 (s=0.64): old=0.410  new=0.776
        Day 6 (s=0.96): old=0.920  new=0.997

    Args:
        t:      time tensor
        t0:     window start
        t1:     window end (global cap)
        v:      drawdown rate tensor (m/d, negative)
        power:  exponent for end-bias term (default 2.0)
        mid_w:  bell intensity for mid-time compensation (default 0.4, range 0.3~0.5)
    """
    if t1 <= t0:
        return torch.ones_like(t)
    # per-sample upper bound
    with torch.no_grad():
        t_end = Tend_of_v(v)
    t1_t = torch.full_like(t, float(t1))
    t_hi = torch.minimum(t1_t, t_end)
    denom = (t_hi - float(t0)).clamp_min(1e-12)
    s = (t - float(t0)) / denom
    s = torch.clamp(s, 0.0, 1.0)
    w_end = s.pow(float(power))
    w_mid = 4.0 * s * (1.0 - s)  # bell peak at s=0.5
    return w_end + float(mid_w) * w_mid  # combined weight


PSI_RANGE = 80.0
CLAMP_BC = 2.0 * PSI_RANGE


def smoothstep01(s: torch.Tensor) -> torch.Tensor:
    s = torch.clamp(s, 0.0, 1.0)
    return s * s * (3.0 - 2.0 * s)


def _mlp3(width: int, depth: int) -> nn.Module:
    # 输入层变成了 4 维：x, z, t, v
    layers = [nn.Linear(4, width), nn.Tanh()]
    for _ in range(max(0, depth - 2)):
        layers += [nn.Linear(width, width), nn.Tanh()]
    layers += [nn.Linear(width, 1)]
    return nn.Sequential(*layers)


class PINN_SpaceTime(nn.Module):
    def __init__(self, width: int = 128, depth: int = 6, t0: float = 0.0, t1: float = float(T_MAX), *,
                 g_mode: str = 'exp', g_tau: float = 2.0, zero_init_last: bool = True):
        super().__init__()
        self.t0 = float(t0)
        self.t1 = float(t1)
        self.g_mode = str(g_mode).lower().strip()
        self.g_tau = float(g_tau)
        self.net = _mlp3(width, depth)
        self.register_buffer('x0', torch.tensor(0.0))
        self.register_buffer('x1', torch.tensor(DOMAIN_L))
        self.register_buffer('z0', torch.tensor(Z0_BED))
        self.register_buffer('z1', torch.tensor(Z_TOP))
        self.register_buffer('tt0', torch.tensor(self.t0))
        self.register_buffer('tt1', torch.tensor(self.t1))
        if zero_init_last:
            last = None
            for m in self.net.modules():
                if isinstance(m, nn.Linear):
                    last = m
            if last is not None:
                nn.init.zeros_(last.weight)
                nn.init.zeros_(last.bias)

    def g(self, t: torch.Tensor, v: torch.Tensor = None) -> torch.Tensor:
        """IC gate based on per-scenario normalized progress s=t/T_end(v).

        When v is provided, use g(s)=1-exp(-s/alpha) so fast and slow drawdown
        scenarios release the transient correction on a comparable relative timeline.
        When v is None, fall back to the original absolute-time gate for compatibility.
        """
        if self.t1 <= self.t0:
            return torch.zeros_like(t)

        if self.g_mode in ['exp', 'exponential'] and v is not None:
            t_end = Tend_of_v(v)
            s = torch.clamp(t / (t_end + 1e-12), 0.0, 1.0)
            raw_tau = float(getattr(self, 'g_tau', 2.0))
            alpha = raw_tau if raw_tau < 1.0 else 0.12
            alpha = max(alpha, 1e-6)
            g = 1.0 - torch.exp(-s / alpha)
            return torch.clamp(g, 0.0, 1.0)

        tt = torch.clamp(t - self.t0, min=0.0)
        if self.g_mode in ['exp', 'exponential']:
            tau = max(float(getattr(self, 'g_tau', 2.0)), 1e-6)
            g = 1.0 - torch.exp(-tt / tau)
            return torch.clamp(g, 0.0, 1.0)
        s = tt / (self.t1 - self.t0 + 1e-12)
        s = torch.clamp(s, 0.0, 1.0)
        if self.g_mode == 'smoothstep':
            return smoothstep01(s)
        return s

    def forward(self, x: torch.Tensor, z: torch.Tensor, t: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        """Parametric transient head field ψ(x,z,t;v).

        Notes:
          - v is the reservoir drawdown rate (m/d), negative for drawdown.
          - We *require* explicit v to avoid silent leakage into a default scenario.
        """
        if v is None:
            raise ValueError('Parametric PINN requires explicit v (m/d). Pass v in model(x,z,t,v).')

        # 1) Frozen high-fidelity steady initial field (t=0 baseline)
        base = STEADY_IC_MODEL(x, z)  # keep grads wrt x,z; steady model params are frozen

        # 2) Normalize x, z, time-progress (per-scenario)
        xs = 2.0 * (x - self.x0) / (self.x1 - self.x0 + 1e-12) - 1.0
        zs = 2.0 * (z - self.z0) / (self.z1 - self.z0 + 1e-12) - 1.0

        # IMPORTANT: use per-scenario timeline to avoid compressing fast cases in global T_MAX.
        # Map physical time t (days) to progress s in [0,1] via T_end(v).
        t_end = Tend_of_v(v)  # (n,1)
        s = t / (t_end + 1e-12)
        if getattr(self, "extended_time", False):
            ts = torch.clamp(2.0 * s - 1.0, -1.0, 3.0)
        else:
            ts = 2.0 * torch.clamp(s, 0.0, 1.0) - 1.0

        # 3) Normalize scenario parameter v to [-1, 1]
        v_min, v_max = float(V_MIN), float(V_MAX)
        vs = 2.0 * (v - v_min) / (v_max - v_min + 1e-12) - 1.0

        # 4) Neural correction term Δψ with right-boundary hard decay
        N = self.net(torch.cat([xs, zs, ts, vs], dim=1))
        delta = PSI_RANGE * torch.tanh(N)
        fac_right = (self.x1 - x) / (self.x1 - self.x0 + 1e-12)
        delta = delta * fac_right

        # 5) Hard constraint: ψ(t=0)=base; ramp in correction with g(t)
        psi = base + delta
        return torch.clamp(psi, -CLAMP_BC, CLAMP_BC)


PDE_SCALE = 400.0


def loss_ic_soft(model, n: int, *, v_values: Optional[List[float]] = None,
                 x_bias_ratio: Optional[float] = None) -> torch.Tensor:
    """Soft initial-condition loss at t=0 against the frozen steady initial field."""
    n = int(n)
    if n <= 0:
        return torch.tensor(0.0, device=device)

    x, z, _, _ = sample_interior_day_parametric(
        n, 0.0, 0.0, focus_line=None, end_ratio=0.0, bias_power=1.0,
        v=None, require_grad_v=False
    )
    x = x.detach()
    z = z.detach()

    if v_values is not None and len(v_values) > 0:
        v_np = np.random.choice(np.asarray(v_values, dtype=np.float32), size=n, replace=True)
        v = torch.as_tensor(v_np, device=device, dtype=torch.float32).view(-1, 1)
    else:
        v = (V_MIN + (V_MAX - V_MIN) * torch.rand(n, 1, device=device, dtype=torch.float32))

    if x_bias_ratio is not None:
        pass

    t = torch.zeros_like(x)
    pred = model(x, z, t, v)
    with torch.no_grad():
        target = STEADY_IC_MODEL(x, z)
    return torch.mean((pred - target) ** 2)


def get_grads(model, x, z, t, v, create_graph=True):
    # 【新增】传入了第四维 v
    psi = model(x, z, t, v)
    psi_x = grad(psi.sum(), x, create_graph=create_graph)[0]
    psi_z = grad(psi.sum(), z, create_graph=create_graph)[0]
    psi_t = grad(psi.sum(), t, create_graph=create_graph)[0]
    # 注意：PDE 方程本身没有对 v 的偏导数要求，所以不需要求 psi_v
    return (psi, psi_x, psi_z, psi_t)


def pde_residual(model, x, z, t, v):
    # 【新增】将 v 传递给 get_grads
    psi, px, pz, pt = get_grads(model, x, z, t, v, create_graph=True)
    K = K_from_table(psi)
    M = vg_storage_M(psi)
    qx = -K * px
    qz = -K * (pz + 1.0)
    dqxdx = grad(qx, x, grad_outputs=torch.ones_like(qx), retain_graph=True, create_graph=True)[0]
    dqzdz = grad(qz, z, grad_outputs=torch.ones_like(qz), retain_graph=True, create_graph=True)[0]
    return M * pt + dqxdx + dqzdz


def eval_mass_balance_proxy(model, x, z, t, v):
    """轻量版瞬态质量守恒代理指标（不进 loss，仅评估用）。
    MB_proxy = mean|M(ψ)·ψ_t + ∂q_x/∂x + ∂q_z/∂z|
    即 PDE 残差的绝对值统计量。
    """
    res = pde_residual(model, x, z, t, v)
    return {
        'mb_mean': float(res.abs().mean().detach().cpu()),
        'mb_p95': float(torch.quantile(res.abs().detach().cpu(), 0.95))
    }


def transient_mass_balance_integral(model, t_val, v_val, n_int=2048, n_bnd=512, eps=1e-12):
    """积分形式瞬态质量守恒监测指标（仅评估用，不进 loss）。

    形式：
        ∫Ω M(psi) psi_t dΩ + ∫∂Ω q·n dΓ = 0

    返回：
        Sdot, Qleft, Qright, Qtop, Qbed, MB_int
    其中 MB_int 是归一化后的整体失衡量，越小越好。
    """
    L = float(DOMAIN_L)
    z0 = float(Z0_BED)
    ztop = float(Z_TOP)
    m = float(tan_theta)

    # ---------- 1) 域内储水变化项 ----------
    x = torch.rand(int(n_int), 1, device=device, dtype=torch.float32) * L
    zb = z_bed(x)
    h = ztop - zb
    z = zb + torch.rand_like(x) * h
    t = torch.full_like(x, float(t_val))
    v = torch.full_like(x, float(v_val))
    x, z, t, v = make_leaf4(x, z, t, v, require_grad_v=False)

    psi = model(x, z, t, v)
    psi_t = grad(psi.sum(), t, create_graph=False)[0]
    Mv = vg_storage_M(psi)
    Sdot = L * torch.mean(h * (Mv * psi_t))

    # ---------- 2) 左边界 ----------
    zL = torch.linspace(z0, ztop, int(n_bnd), device=device, dtype=torch.float32).view(-1, 1)
    xL = torch.zeros_like(zL)
    tL = torch.full_like(xL, float(t_val))
    vL = torch.full_like(xL, float(v_val))
    xL, zL, tL, vL = make_leaf4(xL, zL, tL, vL, require_grad_v=False)
    psiL = model(xL, zL, tL, vL)
    psiL_x = grad(psiL.sum(), xL, create_graph=False)[0]
    KL = K_from_table(psiL)
    qxL = -KL * psiL_x
    Qleft = (ztop - z0) * torch.mean(-qxL)  # n = (-1, 0)

    # ---------- 3) 右边界 ----------
    xR = torch.full((int(n_bnd), 1), L, device=device, dtype=torch.float32)
    zR = torch.linspace(float(z_bed(xR[:1]).item()), ztop, int(n_bnd), device=device, dtype=torch.float32).view(-1, 1)
    tR = torch.full_like(xR, float(t_val))
    vR = torch.full_like(xR, float(v_val))
    xR, zR, tR, vR = make_leaf4(xR, zR, tR, vR, require_grad_v=False)
    psiR = model(xR, zR, tR, vR)
    psiR_x = grad(psiR.sum(), xR, create_graph=False)[0]
    KR = K_from_table(psiR)
    qxR = -KR * psiR_x
    hR = float(ztop - float(z_bed(xR[:1]).item()))
    Qright = hR * torch.mean(qxR)  # n = (+1, 0)

    # ---------- 4) 顶边界 ----------
    xT = torch.rand(int(n_bnd), 1, device=device, dtype=torch.float32) * L
    zT = torch.full_like(xT, ztop)
    tT = torch.full_like(xT, float(t_val))
    vT = torch.full_like(xT, float(v_val))
    xT, zT, tT, vT = make_leaf4(xT, zT, tT, vT, require_grad_v=False)
    psiT = model(xT, zT, tT, vT)
    psiT_z = grad(psiT.sum(), zT, create_graph=False)[0]
    KT = K_from_table(psiT)
    qzT = -KT * (psiT_z + 1.0)
    Qtop = L * torch.mean(qzT)  # n = (0, +1)

    # ---------- 5) 底边界 ----------
    xB = torch.rand(int(n_bnd), 1, device=device, dtype=torch.float32) * L
    zB = z_bed(xB)
    tB = torch.full_like(xB, float(t_val))
    vB = torch.full_like(xB, float(v_val))
    xB, zB, tB, vB = make_leaf4(xB, zB, tB, vB, require_grad_v=False)
    psiB = model(xB, zB, tB, vB)
    psiB_x, psiB_z = grad(psiB.sum(), (xB, zB), create_graph=False)
    KB = K_from_table(psiB)
    qxB = -KB * psiB_x
    qzB = -KB * (psiB_z + 1.0)
    # 底边界 outward normal * ds/dx = (m, -1)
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


def huber_per_elem(e, delta=1.0):
    a = e.abs()
    return torch.where(a <= delta, 0.5 * a * a, delta * (a - 0.5 * delta))


CLAMP_QN = 10.0 * VG['Ks']
K_EPS = 0.0001


def loss_pde_day(model, n, t0, t1, focus_line=None, rar_buffer=None, rar_ratio=0.35, end_ratio=0.8, bias_power=1.0,
                 w_power=2.0):
    if rar_buffer is not None and len(rar_buffer) > 0 and (rar_ratio > 0.0):
        n_rar = int(n * rar_ratio)
        n_rand = n - n_rar
        pack = rar_buffer.sample(n_rar)
        if pack is None:
            x, z, t, v = sample_interior_day_parametric(n, t0, t1, focus_line=focus_line, end_ratio=end_ratio,
                                                        bias_power=bias_power, v=None, require_grad_v=True)
        else:
            # 取出 RAR buffer 中的 4 个特征
            xr, zr, tr, vr = pack[0], pack[1], pack[2], pack[3]

            # 随机采样普通点，并配上随机 v
            xu, zu, tu, vu = sample_interior_day_parametric(n_rand, t0, t1, focus_line=focus_line, end_ratio=end_ratio,
                                                            bias_power=bias_power, v=None, require_grad_v=True)

            # 将困难点和普通点拼接
            x = torch.cat([xu, xr], dim=0)
            z = torch.cat([zu, zr], dim=0)
            t = torch.cat([tu, tr], dim=0)
            v = torch.cat([vu, vr], dim=0)

            idx = torch.randperm(x.shape[0], device=device)
            x, z, t, v = (x[idx], z[idx], t[idx], v[idx])
    else:
        x, z, t, v = sample_interior_day_parametric(n, t0, t1, focus_line=focus_line, end_ratio=end_ratio,
                                                    bias_power=bias_power, v=None, require_grad_v=True)

    res = pde_residual(model, x, z, t, v)
    w = end_weight_parametric(t, t0, t1, v, power=w_power)
    r = res * PDE_SCALE
    L = huber_per_elem(r, delta=1.0)
    huber_loss = torch.mean(w * L)
    raw_mean_abs = res.detach().abs().mean()
    return huber_loss, raw_mean_abs


def loss_pde_fixed_t(model, n, t_fixed, focus_line=None):
    huber_loss, _ = loss_pde_day(model, n, t_fixed, t_fixed, focus_line=focus_line, rar_ratio=0.0, end_ratio=0.0)
    return huber_loss


def loss_right_dirichlet(model, n, t0, t1, end_ratio=0.8, bias_power=1.0, w_power=2.0):
    x, z, t = sample_boundary_day(n, 'right', t0, t1, end_ratio=end_ratio, bias_power=bias_power)
    v = V_MIN + torch.rand_like(x) * (V_MAX - V_MIN)  # 【新增】
    psi = model(x, z, t, v)
    e = psi - (H2 - z)
    w = end_weight_parametric(t, t0, t1, v, power=w_power)
    return torch.mean(w * huber_per_elem(e, delta=CLAMP_BC))


def loss_right_dirichlet_fixed_t(model, n, t_fixed): return loss_right_dirichlet(model, n, t_fixed, t_fixed,
                                                                                 end_ratio=0.0)


def loss_v_smooth_day(model, n, t0, t1, *, mode: str = 'curvature', end_ratio=0.8, bias_power=1.0):
    """Encourage smoothness in the v-direction for the parametric PINN.
    mode:
      - 'curvature' : penalize d2psi/dv2 (preferred: smooth but not flat)
      - 'grad'      : penalize dpsi/dv
    """
    n = int(n)
    if n <= 0:
        return torch.tensor(0.0, device=device)
    x, z, t, v = sample_interior_day_parametric(n, t0, t1, focus_line=None, end_ratio=end_ratio, bias_power=bias_power,
                                                v=None, require_grad_v=True)
    psi = model(x, z, t, v)
    psi_v = grad(psi.sum(), v, create_graph=True)[0]
    mode = str(mode).lower().strip()
    if mode in ['curvature', 'vv', 'second', 'd2']:
        psi_vv = grad(psi_v.sum(), v, create_graph=True)[0]
        return torch.mean(psi_vv ** 2)
    return torch.mean(psi_v ** 2)


def loss_left_submerged_dirichlet(model, n, t0, t1, end_ratio=0.8, bias_power=1.0, w_power=2.0):
    n = int(n)
    x = torch.zeros(n, 1, device=device)
    v = V_MIN + torch.rand(int(n), 1, device=device) * (V_MAX - V_MIN)  # random scenario
    t = sample_t_day_given_v(int(n), t0, t1, v, end_ratio=end_ratio, bias_power=bias_power)

    H = Hres_of_t_v(t, v)  # 【关键】基于工况动态算出每根水柱的真实水位
    zb, zt = (z_bed(x), z_top(x))
    z_hi = torch.max(torch.min(H, zt), zb)
    z = zb + torch.rand(n, 1, device=device) * (z_hi - zb + 1e-12)

    x, z, t, v = x.requires_grad_(True), z.requires_grad_(True), t.requires_grad_(True), v.requires_grad_(True)
    psi = model(x, z, t, v)
    e = psi - (H - z)
    w = end_weight_parametric(t, t0, t1, v, power=w_power)
    return torch.mean(w * huber_per_elem(e, delta=CLAMP_BC))


@torch.no_grad()
@torch.no_grad()
def monitor_right_bc_mean_abs(model, n=512, t_eval=0.0, v_val: float = -3.0):
    """右边界定水头误差监控。注意必须显式给工况 v_val。"""
    x = torch.full((int(n), 1), float(DOMAIN_L), device=device)
    zb = z_bed(x)
    zt = z_top(x)
    z = zb + torch.rand_like(x) * (zt - zb)
    t = torch.full_like(x, float(t_eval))
    v = torch.full_like(x, float(v_val))
    psi = model(x, z, t, v)
    target = H2 - z
    return torch.mean(torch.abs(psi - target)).item()


def loss_left_submerged_dirichlet_fixed_t(model, n, t_fixed): return loss_left_submerged_dirichlet(model, n, t_fixed,
                                                                                                   t_fixed,
                                                                                                   end_ratio=0.0)


def loss_left_seepage_face(model, n, t0, t1, end_ratio=0.8, bias_power=1.0, w_power=2.0):
    n = int(n)
    x = torch.zeros(n, 1, device=device)
    v = V_MIN + torch.rand(int(n), 1, device=device) * (V_MAX - V_MIN)  # random scenario
    t = sample_t_day_given_v(int(n), t0, t1, v, end_ratio=end_ratio, bias_power=bias_power)

    H = Hres_of_t_v(t, v)  # 【关键】
    zb, zt = (z_bed(x), z_top(x))
    zmin = torch.max(H, zb)

    # 在水面以上的干区(暴露区)采样 z
    n_band = int(n * LEFT_BAND_RATIO)
    n_uni = n - n_band
    z_band = H[:n_band] + torch.rand(n_band, 1, device=device) * LEFT_BAND
    z_uni = zmin[n_band:] + torch.rand(n_uni, 1, device=device) * (zt[n_band:] - zmin[n_band:] + 1e-12)
    z = torch.cat([z_band, z_uni], dim=0)
    z = torch.min(torch.max(z, torch.max(H + 0.001, zb)), zt)

    idx = torch.randperm(n, device=device)
    x, z, t, v = x[idx], z[idx], t[idx], v[idx]
    x, z, t, v = x.requires_grad_(True), z.requires_grad_(True), t.requires_grad_(True), v.requires_grad_(True)

    psi, px, pz, _ = get_grads(model, x, z, t, v, create_graph=True)
    K = K_from_table(psi)
    qn = K * px  # raw outward Darcy flux at the left boundary; no clipping

    # Complete seepage-face complementarity; same formulation as boundary-only HIC.
    # r=0 iff psi<=0, qn>=0 and psi*qn=0.
    # Multiplying the dimensionless residual by 30 restores head units; the
    # squared residual is therefore 900 times the dimensionless squared value.
    # Original sampling, time weighting, outer weights and loss groups are kept.
    P_scale = 30.0
    Q_scale = float(VG['Ks'])
    a = -psi / P_scale
    b = qn / Q_scale
    r_seep = P_scale * torch.minimum(a, b)

    w = end_weight_parametric(t, t0, t1, v, power=w_power)
    return torch.mean(w * r_seep.square())


def loss_left_seepage_face_fixed_t(model, n, t_fixed): return loss_left_seepage_face(model, n, t_fixed, t_fixed,
                                                                                     end_ratio=0.0)


def loss_top_noflow_flux(model, n, t0, t1, end_ratio=0.8, bias_power=1.0, w_power=2.0):
    x, z, t = sample_boundary_day(n, 'top', t0, t1, end_ratio=end_ratio, bias_power=bias_power)
    v = V_MIN + torch.rand_like(x) * (V_MAX - V_MIN)  # 【新增】
    psi, px, pz, _ = get_grads(model, x, z, t, v, create_graph=True)
    K = K_from_table(psi)
    qz = -K * (pz + 1.0)
    e = qz / (K + K_EPS)
    w = end_weight_parametric(t, t0, t1, v, power=w_power)
    return torch.mean(w * e ** 2)


def loss_top_noflow_flux_fixed_t(model, n, t_fixed): return loss_top_noflow_flux(model, n, t_fixed, t_fixed,
                                                                                 end_ratio=0.0)


def bed_no_flow_residual(psi, x, z, bed_dzdx_fn_):
    psi_x = torch.autograd.grad(psi.sum(), x, create_graph=True)[0]
    psi_z = torch.autograd.grad(psi.sum(), z, create_graph=True)[0]
    h_x = psi_x
    h_z = psi_z + 1.0
    dzdx = bed_dzdx_fn_(x)
    n_x = dzdx
    n_z = -torch.ones_like(dzdx)
    n_norm = torch.sqrt(n_x * n_x + n_z * n_z + 1e-12)
    n_x = n_x / n_norm
    n_z = n_z / n_norm
    r = h_x * n_x + h_z * n_z
    return r


def bed_outward_flux_qn(psi, x, z, bed_dzdx_fn_):
    """Bottom outward normal flux q·n_hat. Positive means outward leakage through the bed."""
    psi_x = torch.autograd.grad(psi.sum(), x, create_graph=True)[0]
    psi_z = torch.autograd.grad(psi.sum(), z, create_graph=True)[0]
    K = K_from_table(psi)
    qx = -K * psi_x
    qz = -K * (psi_z + 1.0)
    dzdx = bed_dzdx_fn_(x)
    n_norm = torch.sqrt(dzdx * dzdx + 1.0 + 1e-12)
    qn = (dzdx * qx - qz) / n_norm
    return qn


def _get_left_exit_from_phreatic_cache(phreatic_cache, day: int, tol_x: float = 1e-3):
    if phreatic_cache is None or int(day) not in phreatic_cache:
        return None
    x_np, z_np = phreatic_cache[int(day)]
    if x_np is None or len(x_np) == 0:
        return None
    x0 = float(x_np.min())
    mask = abs(x_np - x0) <= float(tol_x)
    if mask.any():
        z_exit = float(z_np[mask].max())
    else:
        z_exit = float(z_np.max())
    return (x0, z_exit)


def loss_left_seepageface_dirichlet_segment_fixed_t(model, phreatic_cache, *, day: int, v_val: float, n: int = 512,
                                                    tol_x: float = 1e-3, qn_tol: float = 0.0,
                                                    add_no_flow_above: bool = True, n_above: int = 256):
    info = _get_left_exit_from_phreatic_cache(phreatic_cache, int(day), tol_x=float(tol_x))
    if info is None:
        return None
    x0, z_exit_ref = info
    t = torch.full((int(n), 1), float(day), device=device)
    x = torch.full((int(n), 1), float(x0), device=device)
    v = torch.full_like(x, float(v_val))
    H = Hres_of_t_v(t, v)
    zb = z_bed(x)
    z_start = torch.max(H, zb)
    if float(z_exit_ref) <= float(z_start.min().detach().item()) + 1e-06:
        return None
    z_end = torch.full_like(z_start, float(z_exit_ref))
    z = z_start + torch.rand_like(x) * (z_end - z_start)
    x, z, t = make_leaf(x, z, t)
    psi, px, _, _ = get_grads(model, x, z, t, v, create_graph=True)
    lpsi = huber_per_elem(psi, delta=1.0)
    K = K_from_table(psi)
    qn = K * px
    lqn = torch.relu(float(qn_tol) - qn) ** 2
    loss = torch.mean(lpsi + lqn)
    # Explicit outlet-point anchor at (x=x0, z=z_exit_ref): stabilize left-end prediction
    xe = torch.full((1, 1), float(x0), device=device)
    ze = torch.full((1, 1), float(z_exit_ref), device=device)
    te = torch.full((1, 1), float(day), device=device)
    ve = torch.full_like(xe, float(v_val))
    psi_e = model(xe, ze, te, ve)
    loss = loss + torch.mean(huber_per_elem(psi_e, delta=1.0))
    if add_no_flow_above and int(n_above) > 0:
        na = int(n_above)
        ta = torch.full((na, 1), float(day), device=device)
        xa = torch.full((na, 1), float(x0), device=device)
        za0 = torch.full((na, 1), float(z_exit_ref), device=device)
        za1 = z_top(xa)
        if float(torch.max(za1 - za0).detach().item()) > 1e-06:
            za = za0 + torch.rand_like(xa) * (za1 - za0)
            xa, za, ta = make_leaf(xa, za, ta)
            v_a = torch.full_like(xa, float(v_val))
            psi_a, px_a, _, _ = get_grads(model, xa, za, ta, v_a, create_graph=True)
            K_a = K_from_table(psi_a)
            qn_a = K_a * px_a
            loss_above = torch.mean(qn_a ** 2 + torch.relu(psi_a) ** 2)
            loss = loss + 0.25 * loss_above
    return loss


def loss_bed_noflow_flux(model, n, t0, t1, end_ratio=0.8, bias_power=1.0, w_power=2.0, *,
                         hotspot_ratio: float = BED_HOT_RATIO, hotspot_xmin: float = BED_HOT_XMIN,
                         hotspot_xmax: float = BED_HOT_XMAX, fast_v_power: float = BED_FAST_V_POWER,
                         topk_frac: float = 0.10, topk_w: float = 8.0, int_w: float = 5.0,
                         hot_w: float = 3.0, stab_w: float = BED_STAB_W,
                         anchor_ratio: float = BED_ANCHOR_RATIO):
    """Strong one-sided bed leakage penalty with a small stabilizer.

    Main term: only punish outward leakage through the bed (q_n > 0).
    Stabilizer: add a tiny two-sided penalty to avoid batch-level bed loss collapsing to exact zero
    when the sampler misses the narrow leakage kernel.
    """
    x, z, t, v = sample_bed_boundary_hotspot_parametric(
        n, t0, t1, hotspot_ratio=hotspot_ratio, hotspot_xmin=hotspot_xmin, hotspot_xmax=hotspot_xmax,
        fast_v_power=fast_v_power, end_ratio=max(float(end_ratio), float(BED_END_RATIO_MIN)),
        bias_power=max(float(bias_power), float(BED_BIAS_POWER_MIN)), anchor_ratio=anchor_ratio
    )
    psi = model(x, z, t, v)
    qn = bed_outward_flux_qn(psi, x, z, bed_dzdx_fn)
    qn_nd = qn / (float(VG['Ks']) + 1e-12)

    # Main one-sided leakage term and tiny stabilizer.
    leak = F.relu(qn_nd)
    w = end_weight_parametric(t, t0, t1, v, power=w_power)
    w = w / (torch.mean(w) + 1e-12)
    leak_w = torch.sqrt(torch.clamp(w, min=0.0) + 1e-12) * leak

    # 1) weighted mean outward leakage + tiny two-sided stabilizer
    L_mean = torch.mean(w * leak ** 2) + float(stab_w) * torch.mean(w * qn_nd ** 2)

    # 2) worst top-k outward leakage
    flat = leak_w.view(-1)
    k = max(1, int(float(topk_frac) * flat.numel()))
    topk_vals, _ = torch.topk(flat, k=k, largest=True)
    L_topk = torch.mean(topk_vals ** 2)

    # 3) hotspot-band outward leakage (toe region)
    xv = x.view(-1)
    hot_mask = (xv >= float(hotspot_xmin)) & (xv <= float(hotspot_xmax))
    if bool(torch.any(hot_mask)):
        L_hot = torch.mean((leak_w.view(-1)[hot_mask]) ** 2) + float(stab_w) * torch.mean((qn_nd.view(-1)[hot_mask]) ** 2)
    else:
        L_hot = torch.tensor(0.0, device=device)

    # 4) integrated outward leakage along the bed (same t,v across the batch by construction)
    idx = torch.argsort(xv)
    xs_sorted = xv[idx]
    leak_sorted = leak.view(-1)[idx]
    Q_leak_nd = torch.trapezoid(leak_sorted, xs_sorted) / (float(DOMAIN_L) + 1e-12)
    L_int = Q_leak_nd ** 2

    return 1.0 * L_mean + float(topk_w) * L_topk + float(int_w) * L_int + float(hot_w) * L_hot


def loss_bed_noflow_flux_fixed_t(model, n, t_fixed): return loss_bed_noflow_flux(model, n, t_fixed, t_fixed,
                                                                                 end_ratio=0.0)


def _parse_day_value(v):
    if pd.isna(v):
        return None
    if isinstance(v, (int, np.integer)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        if abs(v - round(v)) < 1e-09:
            return int(round(v))
        return None
    s = str(v).strip()
    m = re.search('(-?\\d+)', s)
    if m is None:
        return None
    try:
        return int(m.group(1))
    except Exception:
        return None


def _clean_phreatic_xy(xs: np.ndarray, zs: np.ndarray, *, left_x_tol: float = 1e-3) -> tuple[np.ndarray, np.ndarray]:
    """Clean phreatic polyline points.

    GeoStudio with “潜在渗流面” often outputs a *vertical segment* at the left boundary (x≈0),
    i.e. many points share the same minimal x. For our purpose, ONLY the highest point at x=0
    is the outlet; the rest should not be treated as part of the phreatic curve z(x).

    Rules:
    - Drop NaN/inf.
    - Let x0 = min(x). For points with |x-x0|<=left_x_tol, keep ONLY the one with max z.
    - Sort by x.
    - Drop duplicate x (rounded) by keeping max z.
    """
    xs = np.asarray(xs, dtype=float).reshape(-1)
    zs = np.asarray(zs, dtype=float).reshape(-1)
    mask = np.isfinite(xs) & np.isfinite(zs)
    xs = xs[mask];
    zs = zs[mask]
    if xs.size <= 1:
        return xs, zs

    # Left boundary vertical segment -> keep only highest z at minimal x
    x0 = float(xs.min())
    idx0 = np.where(np.abs(xs - x0) <= float(left_x_tol))[0]
    if idx0.size >= 2:
        k = idx0[np.argmax(zs[idx0])]
        keep = np.ones(xs.shape[0], dtype=bool)
        keep[idx0] = False
        keep[k] = True
        xs = xs[keep];
        zs = zs[keep]

    # sort by x
    order = np.argsort(xs)
    xs = xs[order];
    zs = zs[order]

    # drop duplicate x by keeping max z (conservative for seepage face)
    if xs.size >= 2:
        x_round = np.round(xs, 8)
        uniq = {}
        for x, z in zip(x_round, zs):
            if x not in uniq or z > uniq[x]:
                uniq[x] = z
        xs2 = np.array(sorted(uniq.keys()), dtype=float)
        zs2 = np.array([uniq[x] for x in xs2], dtype=float)
        xs, zs = xs2, zs2

    return xs, zs


def _resample_uniform_x(xs: np.ndarray, zs: np.ndarray, *, n: int = 401) -> tuple[np.ndarray, np.ndarray]:
    """Resample a phreatic polyline onto uniform x-grid (for plotting), assuming xs is sorted."""
    xs = np.asarray(xs, dtype=float).reshape(-1)
    zs = np.asarray(zs, dtype=float).reshape(-1)
    if xs.size <= 2 or xs.size != zs.size:
        return xs, zs
    xmin, xmax = float(xs.min()), float(xs.max())
    if xmax - xmin < 1e-9:
        return xs, zs
    x_u = np.linspace(xmin, xmax, int(n))
    # np.interp requires increasing xs
    z_u = np.interp(x_u, xs, zs)
    return x_u, z_u


def _add_day_int_column(df: pd.DataFrame, day_col: str) -> pd.DataFrame:
    days = []
    for v in df[day_col].values:
        days.append(_parse_day_value(v))
    df = df.copy()
    df['_day_int_'] = days
    df = df[~df['_day_int_'].isna()]
    df['_day_int_'] = df['_day_int_'].astype(int)
    return df


def _dedup_curve_by_x_max(x_np: np.ndarray, z_np: np.ndarray, *, tol: float = 1e-06) -> tuple[np.ndarray, np.ndarray]:
    x_np = np.asarray(x_np, dtype=np.float64).reshape(-1)
    z_np = np.asarray(z_np, dtype=np.float64).reshape(-1)
    if x_np.size == 0:
        return (x_np, z_np)
    if x_np.size != z_np.size:
        n = min(x_np.size, z_np.size)
        x_np = x_np[:n]
        z_np = z_np[:n]
    order = np.argsort(x_np)
    x = x_np[order]
    z = z_np[order]
    xs = []
    zs = []
    i = 0
    n = x.size
    tol = float(max(tol, 0.0))
    if tol <= 0.0:
        xu = {}
        for xi, zi in zip(x, z):
            if xi in xu:
                xu[xi] = max(xu[xi], zi)
            else:
                xu[xi] = zi
        xs = np.array(sorted(xu.keys()), dtype=np.float64)
        zs = np.array([xu[xi] for xi in xs], dtype=np.float64)
        return (xs, zs)
    while i < n:
        x0 = x[i]
        zmax = z[i]
        j = i + 1
        while j < n and abs(float(x[j]) - float(x0)) <= tol:
            if z[j] > zmax:
                zmax = z[j]
            j += 1
        xs.append(x0)
        zs.append(zmax)
        i = j
    return (np.asarray(xs, dtype=np.float64), np.asarray(zs, dtype=np.float64))


def build_phreatic_cache_from_csv(csv_path: str, x_col='X', y_col='Y', day_col='Day', *,
                                  return_seepage_face: bool = False, seep_x_tol: float = 0.001,
                                  seep_min_dz: float = 0.2, drop_left_vertical_segment: bool = True):
    df = pd.read_csv(csv_path)
    if day_col not in df.columns:
        cand = [c for c in df.columns if c.lower() in ['day', 'days', 'time', 't']]
        if len(cand) > 0:
            day_col = cand[0]
        else:
            raise ValueError(f"CSV missing '{day_col}' (or any day/time-like column). Columns={list(df.columns)}")
    if x_col not in df.columns or y_col not in df.columns:
        x_cand = [c for c in df.columns if c.strip().lower() in ['x', 'x(m)', 'x_m', 'xcoord', 'x-coordinate']]
        y_cand = [c for c in df.columns if c.strip().lower() in ['y', 'z', 'y(m)', 'z(m)', 'elev', 'elevation']]
        if len(x_cand) == 0 or len(y_cand) == 0:
            raise ValueError(f'CSV missing X/Y columns. Columns={list(df.columns)}')
        x_col = x_cand[0]
        y_col = y_cand[0]
    df = _add_day_int_column(df, day_col)
    cache = {}
    seepface = {} if bool(return_seepage_face) else None
    tol_x = float(max(seep_x_tol, 0.0))
    for d, sub in df.groupby('_day_int_'):
        sub2 = sub[[x_col, y_col]].dropna()
        if len(sub2) < 2:
            continue
        sub2 = sub2.sort_values(x_col)
        x = sub2[x_col].to_numpy(dtype=np.float64)
        y = sub2[y_col].to_numpy(dtype=np.float64)
        x0 = float(np.min(x))
        if tol_x > 0.0:
            mask0 = np.abs(x - x0) <= tol_x
        else:
            mask0 = x == x0
        n0 = int(np.sum(mask0))
        if n0 >= 1:
            zmin0 = float(np.min(y[mask0]))
            zmax0 = float(np.max(y[mask0]))
        else:
            zmin0 = float('nan')
            zmax0 = float('nan')
        has_seep = bool(
            n0 >= 2 and (np.isfinite(zmin0) and np.isfinite(zmax0)) and (zmax0 - zmin0 >= float(seep_min_dz)))
        if seepface is not None:
            seepface[int(d)] = {'x0': float(x0), 'zmin': float(zmin0), 'zmax': float(zmax0), 'n': int(n0),
                                'has_seepface': bool(has_seep)}
        if bool(drop_left_vertical_segment) and n0 >= 1:
            x_rest = x[~mask0]
            y_rest = y[~mask0]
            if x_rest.size >= 1:
                x_u, y_u = _dedup_curve_by_x_max(x_rest, y_rest, tol=0.0)
                x_u = np.concatenate([np.array([x0], dtype=np.float64), x_u], axis=0)
                y_u = np.concatenate([np.array([zmax0], dtype=np.float64), y_u], axis=0)
            else:
                x_u = np.array([x0], dtype=np.float64)
                y_u = np.array([zmax0], dtype=np.float64)
        else:
            x_u, y_u = _dedup_curve_by_x_max(x, y, tol=float(tol_x))
        if has_seep:
            print(
                f'[WARN] Day{int(d)} phreatic CSV has multi-valued x≈{x0:.6g} (z-range {zmin0:.3f}~{zmax0:.3f} m). Route-1: keep only exit point for z(x); treat the rest as seepage-face indicator.')
        if x_u.size > 1:
            order = np.argsort(x_u)
            x_u = x_u[order]
            y_u = y_u[order]
        cache[int(d)] = (x_u, y_u)
    if len(cache) == 0:
        raise ValueError('Phreatic cache is empty: cannot parse any valid day groups from CSV.')
    if seepface is None:
        return cache
    return (cache, seepface)


def sample_phreatic_points_from_cache(cache: dict, day: int, n: int, *, left_x_max: float | None = 25.0,
                                      left_ratio: float = 0.4, force_front_k: int = 0):
    if cache is None:
        return None
    if int(day) not in cache:
        return None
    x_np, z_np = cache[int(day)]
    x_np = np.asarray(x_np, dtype=np.float64).reshape(-1)
    z_np = np.asarray(z_np, dtype=np.float64).reshape(-1)
    N = len(x_np)
    n = int(n)
    if n <= 0 or N < 2:
        return None

    def _pick(idxs, k):
        if k <= 0 or idxs.size == 0:
            return np.empty((0,), dtype=int)
        replace = bool(idxs.size < k)
        return np.random.choice(idxs, size=k, replace=replace)

    front_k = int(max(0, force_front_k))
    front_k = int(min(front_k, n, N))
    if front_k > 0:
        front_idx = np.argsort(x_np)[:front_k].astype(int)
    else:
        front_idx = np.empty((0,), dtype=int)
    remain_n = int(n - front_k)
    avail = np.setdiff1d(np.arange(N, dtype=int), front_idx, assume_unique=False)
    if remain_n <= 0 or avail.size == 0:
        idx = front_idx
    else:
        if left_x_max is None or float(left_ratio) <= 0.0:
            idx_rest = _pick(avail, min(remain_n, avail.size))
        else:
            lx = float(left_x_max)
            lr = float(np.clip(left_ratio, 0.0, 1.0))
            left = avail[x_np[avail] <= lx]
            rest = avail[x_np[avail] > lx]
            n_left = int(round(lr * remain_n))
            n_rest = max(0, remain_n - n_left)
            idx_rest = np.concatenate([_pick(left, n_left), _pick(rest, n_rest)], axis=0)
            if idx_rest.size < remain_n:
                missing = remain_n - idx_rest.size
                idx_rest = np.concatenate([idx_rest, _pick(avail, missing)], axis=0)
            if idx_rest.size > 1:
                np.random.shuffle(idx_rest)
            idx_rest = idx_rest[:remain_n]
        idx = np.concatenate([front_idx, idx_rest], axis=0)
    if idx.size > 1:
        np.random.shuffle(idx)
    idx = idx[:n]
    x = torch.tensor(x_np[idx], device=device, dtype=torch.float32).view(-1, 1)
    z = torch.tensor(z_np[idx], device=device, dtype=torch.float32).view(-1, 1)
    zb = z_bed(x)
    zt = z_top(x)
    z = torch.max(torch.min(z, zt), zb)
    t = torch.full_like(x, float(day))
    return (x, z, t)


def loss_data_phreatic_fixed_t(model, cache: dict, day: int, n: int, *, v_val: float, left_x_max: float | None = 25.0,
                               left_ratio: float = 0.4, force_front_k: int = 0):
    """浸润线数据约束（psi=0）。必须显式指定该数据对应的工况 v_val。"""
    pack = sample_phreatic_points_from_cache(cache, day=day, n=n, left_x_max=left_x_max, left_ratio=left_ratio,
                                             force_front_k=int(force_front_k))
    if pack is None:
        return None
    x, z, t = pack
    v = torch.full_like(x, float(v_val))
    psi = model(x, z, t, v)
    e = psi
    return torch.mean(huber_per_elem(e, delta=1.0))


def build_field_cache_from_csv(csv_path: str, x_col: str = 'X', z_col: str = 'Z', psi_col: str = 'Psi',
                               day_col: str = 'Day', *, value_is_total_head: bool = False, value_is_kpa: bool = False):
    df = pd.read_csv(csv_path)
    if day_col not in df.columns:
        cand = [c for c in df.columns if c.strip().lower() in ['day', 'days', 'time', 't']]
        if len(cand) > 0:
            day_col = cand[0]
        else:
            raise ValueError(f"CSV missing '{day_col}' (or any day/time-like column). Columns={list(df.columns)}")
    if x_col not in df.columns:
        x_cand = [c for c in df.columns if c.strip().lower() in ['x', 'x(m)', 'x_m', 'xcoord', 'x-coordinate']]
        if len(x_cand) == 0:
            raise ValueError(f'CSV missing X column. Columns={list(df.columns)}')
        x_col = x_cand[0]
    if z_col not in df.columns:
        z_cand = [c for c in df.columns if
                  c.strip().lower() in ['z', 'y', 'z(m)', 'y(m)', 'elev', 'elevation', 'zcoord', 'z-coordinate']]
        if len(z_cand) == 0:
            raise ValueError(f'CSV missing Z/Y/elevation column. Columns={list(df.columns)}')
        z_col = z_cand[0]
    if psi_col not in df.columns:
        v_cand = [c for c in df.columns if
                  c.strip().lower() in ['psi', 'pressurehead', 'pressure_head', 'pressure head', 'porepressurehead',
                                        'pore_pressure_head', 'head', 'h', 'totalhead', 'total_head', 'total head',
                                        'value', 'val']]
        if len(v_cand) == 0:
            raise ValueError(f'CSV missing Psi/Head/value column. Columns={list(df.columns)}')
        psi_col = v_cand[0]
    df = _add_day_int_column(df, day_col)
    cache = {}
    for d, sub in df.groupby('_day_int_'):
        sub2 = sub[[x_col, z_col, psi_col]].dropna()
        if len(sub2) < 4:
            continue
        x = sub2[x_col].to_numpy(dtype=np.float64)
        z = sub2[z_col].to_numpy(dtype=np.float64)
        val = sub2[psi_col].to_numpy(dtype=np.float64)
        if value_is_kpa:
            val = val / float(KPA_PER_M)
        if value_is_total_head:
            psi = val - z
        else:
            psi = val
        cache[int(d)] = (x, z, psi)
    if len(cache) == 0:
        raise ValueError('Field cache is empty: cannot parse any valid day groups from CSV.')
    return cache


def _infer_day_from_filename(path: str, *, regex_pat: str = 'day\\s*([0-9]+)'):
    base = os.path.basename(path)
    m = re.search(regex_pat, base, flags=re.IGNORECASE)
    if m:
        return int(m.group(1))
    m = re.search('(\\d+)', base)
    if m:
        return int(m.group(1))
    return None


def build_field_cache_from_excels(path_or_glob: str, *, sheet_name=0, x_col: str = 'x_m', z_col: str = 'y_m',
                                  psi_col: str = 'pressure head', total_head_col: str = 'TotalHead',
                                  filename_day_regex: str = 'day\\s*([0-9]+)', value_is_total_head: bool = False,
                                  value_is_kpa: bool = False, drop_outside_domain: bool = True,
                                  validate_total_head: bool = True, total_head_tol_m: float = 0.001):
    paths = []
    if path_or_glob is None:
        return {}
    if os.path.isdir(path_or_glob):
        paths = sorted(glob.glob(os.path.join(path_or_glob, '*.xlsx')))
    else:
        paths = sorted(glob.glob(path_or_glob))
        if len(paths) == 0 and os.path.isfile(path_or_glob):
            paths = [path_or_glob]
    if len(paths) == 0:
        raise FileNotFoundError(f'No Excel files found for: {path_or_glob}')
    cache = {}

    def _colmap(cols):
        mp = {}
        for c in cols:
            key = str(c).strip().lower()
            mp[key] = c
        return mp

    for p in paths:
        day = _infer_day_from_filename(p, regex_pat=filename_day_regex)
        if day is None:
            print(f'[WARN] Skip field Excel (cannot infer day): {p}')
            continue
        df = pd.read_excel(p, sheet_name=sheet_name)
        if df is None or len(df) == 0:
            continue
        cmap = _colmap(df.columns)

        def _pick(name, candidates):
            if name is not None and str(name).strip().lower() in cmap:
                return cmap[str(name).strip().lower()]
            for cand in candidates:
                if cand in cmap:
                    return cmap[cand]
            return None

        x_c = _pick(x_col, ['x_m', 'x', 'x(m)', 'xcoord', 'x-coordinate', 'x coordinate'])
        z_c = _pick(z_col, ['y_m', 'z_m', 'y', 'z', 'y(m)', 'z(m)', 'elev', 'elevation', 'ycoord', 'zcoord'])
        psi_c = _pick(psi_col, ['pressure head', 'pressure_head', 'pressurehead', 'psi', 'phead', 'pore pressure head'])
        th_c = _pick(total_head_col, ['totalhead', 'total head', 'head_total', 'total_head', 'h_total', 'h'])
        if x_c is None or z_c is None:
            print(f'[WARN] Skip field Excel (missing x/z columns): {p}. Columns={list(df.columns)}')
            continue
        x_np = pd.to_numeric(df[x_c], errors='coerce').to_numpy(dtype=np.float64)
        z_np = pd.to_numeric(df[z_c], errors='coerce').to_numpy(dtype=np.float64)
        psi_np = None
        used_total = False
        if value_is_total_head:
            if th_c is None:
                print(
                    f'[WARN] Skip field Excel (value_is_total_head but no TotalHead): {p}. Columns={list(df.columns)}')
                continue
            v = pd.to_numeric(df[th_c], errors='coerce').to_numpy(dtype=np.float64)
            psi_np = v - z_np
            used_total = True
        elif psi_c is not None:
            v = pd.to_numeric(df[psi_c], errors='coerce').to_numpy(dtype=np.float64)
            psi_np = v
        elif th_c is not None:
            v = pd.to_numeric(df[th_c], errors='coerce').to_numpy(dtype=np.float64)
            psi_np = v - z_np
            used_total = True
        else:
            print(f'[WARN] Skip field Excel (missing psi/TotalHead): {p}. Columns={list(df.columns)}')
            continue
        if value_is_kpa:
            psi_np = psi_np / float(KPA_PER_M)
        msk = np.isfinite(x_np) & np.isfinite(z_np) & np.isfinite(psi_np)
        x_np, z_np, psi_np = (x_np[msk], z_np[msk], psi_np[msk])
        if drop_outside_domain and len(x_np) > 0:
            bed = float(Z0_BED) + x_np * float(tan_theta)
            top = float(Z_TOP)
            tol = 0.001
            msk2 = (x_np >= -tol) & (x_np <= float(DOMAIN_L) + tol) & (z_np >= bed - tol) & (z_np <= top + tol)
            x_np, z_np, psi_np = (x_np[msk2], z_np[msk2], psi_np[msk2])
        if len(x_np) < 8:
            continue
        abspsi = np.abs(psi_np[np.isfinite(psi_np)])
        if abspsi.size == 0:
            continue
        psi_scale = float(np.nanpercentile(abspsi, 95))
        psi_scale = max(psi_scale, 1.0)
        if validate_total_head and th_c is not None and (psi_c is not None) and (not value_is_total_head) and (
                not value_is_kpa):
            x_raw = pd.to_numeric(df[x_c], errors='coerce').to_numpy(dtype=np.float64)
            z_raw = pd.to_numeric(df[z_c], errors='coerce').to_numpy(dtype=np.float64)
            th_raw = pd.to_numeric(df[th_c], errors='coerce').to_numpy(dtype=np.float64)
            psi_raw = pd.to_numeric(df[psi_c], errors='coerce').to_numpy(dtype=np.float64)
            m0 = np.isfinite(x_raw) & np.isfinite(z_raw) & np.isfinite(th_raw) & np.isfinite(psi_raw)
            if np.any(m0):
                diff = psi_raw[m0] - (th_raw[m0] - z_raw[m0])
                md = float(np.nanmedian(np.abs(diff)))
                if md > float(total_head_tol_m):
                    print(
                        f'[WARN] Field data check (Day{day}): median|psi - (TotalHead-z)| = {md:.3e} m. Check units/definitions in {os.path.basename(p)}.')
        cache[int(day)] = (x_np, z_np, psi_np, psi_scale)
    if len(cache) == 0:
        raise ValueError(f'No valid field snapshots were cached from Excel files: {path_or_glob}')
    days = sorted(cache.keys())
    print(f'[INFO] Cached full-field psi snapshots from Excel: {len(days)} day(s), day range [{days[0]}, {days[-1]}].')
    if len(cache) == 0:
        print(
            f'[WARN] Field cache is empty after scanning {len(paths)} Excel file(s). Full-field constraint will be disabled.')
    return cache




def sparsify_field_cache_by_xz(cache: dict, *, x_targets=(5.0, 10.0, 20.0, 40.0, 100.0, 200.0, 300.0, 380.0),
                               x_tol: float = 3.0, z_mode: str = 'fraction',
                               z_fracs=(0.2, 0.5, 0.8), z_abs=None,
                               front_x_threshold: float = 40.0,
                               front_zero_offsets=(8.0, 5.0, 3.0, 1.0, 0.0, -1.0, -3.0, -5.0, -10.0, -20.0),
                               front_z_fracs=(0.1, 0.3, 0.5, 0.7, 0.85, 0.95)):
    """将 full-field cache 稀疏化为少量监测点缓存。

    返回格式保持 {day: (x_np, z_np, psi_np, psi_scale)} 不变，便于复用后续训练逻辑。
    x 采用“目标位置附近匹配”而非精确相等；每个 x 只保留少量 z 点，避免整列监督。

    对左前缘（x <= front_x_threshold）采用“围绕 psi≈0 自由面附近 + 更深部一点”的布点策略，
    以增强对左前缘自由面过渡区的约束；其余位置仍采用分位点稀疏取样。
    """
    if cache is None:
        return {}
    out = {}
    x_targets = [float(v) for v in x_targets]
    x_tol = float(abs(x_tol))
    front_x_threshold = float(front_x_threshold)
    front_zero_offsets = [float(v) for v in front_zero_offsets]
    front_z_fracs = [float(v) for v in front_z_fracs]

    for day, entry in cache.items():
        if entry is None or len(entry) < 4:
            continue
        x_np, z_np, psi_np, psi_scale = entry
        x_np = np.asarray(x_np, dtype=np.float64).reshape(-1)
        z_np = np.asarray(z_np, dtype=np.float64).reshape(-1)
        psi_np = np.asarray(psi_np, dtype=np.float64).reshape(-1)
        if x_np.size == 0 or z_np.size == 0 or psi_np.size == 0:
            continue

        keep_idx = []
        for xt in x_targets:
            band_idx = np.where(np.abs(x_np - xt) <= x_tol)[0]
            if band_idx.size == 0:
                # 若容差内没有点，则回退到全局最近点，避免该 x 完全失联
                j = int(np.argmin(np.abs(x_np - xt)))
                band_idx = np.array([j], dtype=int)

            xb = x_np[band_idx]
            zb = z_np[band_idx]
            psib = psi_np[band_idx]

            zmin = float(np.min(zb))
            zmax = float(np.max(zb))
            if zmax - zmin < 1e-8:
                keep_idx.extend([int(band_idx[0])])
                continue

            chosen_local = []
            if float(xt) <= front_x_threshold and band_idx.size >= 2:
                # ---- A) 浸润线附近密集采样 ----
                j_zero = int(np.argmin(np.abs(psib)))
                z_zero = float(zb[j_zero])
                z_targets = [np.clip(z_zero + dz, zmin, zmax) for dz in front_zero_offsets]
                for zt in z_targets:
                    j_local = int(np.argmin(np.abs(zb - float(zt))))
                    chosen_local.append(int(j_local))
                # ---- B) 全列骨架点：覆盖淹没段到非饱和段 ----
                for fr in front_z_fracs:
                    zt = zmin + float(fr) * (zmax - zmin)
                    j_local = int(np.argmin(np.abs(zb - float(zt))))
                    chosen_local.append(int(j_local))
            else:
                if str(z_mode).lower() == 'fraction':
                    z_targets = [zmin + float(fr) * (zmax - zmin) for fr in z_fracs]
                else:
                    z_targets = list(z_abs) if z_abs is not None else []
                for zt in z_targets:
                    j_local = int(np.argmin(np.abs(zb - float(zt))))
                    chosen_local.append(int(j_local))

            # 去重，避免多个 z_target 命中同一点
            chosen_local = sorted(set(chosen_local))
            keep_idx.extend([int(band_idx[jj]) for jj in chosen_local])

        if len(keep_idx) == 0:
            continue

        keep_idx = np.array(sorted(set(keep_idx)), dtype=int)
        out[int(day)] = (x_np[keep_idx], z_np[keep_idx], psi_np[keep_idx], psi_scale)

    if len(out) > 0:
        n_days = len(out)
        pt_counts = [len(v[0]) for v in out.values() if v is not None and len(v) >= 3]
        if len(pt_counts) > 0:
            print(f'[INFO] Sparse monitor cache built: {n_days} day(s), points/day ≈ {int(round(np.mean(pt_counts)))}.')
    return out

def sample_field_points_from_cache(cache: dict, day: int, n: int, *, psi_band: float = 0.5, front_ratio: float = 0.5,
                                   sat_ratio: float = 0.25, left_x_max: float | None = 60.0,
                                   left_front_ratio: float = 0.25, left_strip_ratio: float = 0.25):
    if cache is None:
        return None
    if int(day) not in cache:
        return None
    entry = cache[int(day)]
    if isinstance(entry, (list, tuple)) and len(entry) >= 3:
        x_np, z_np, psi_np = (entry[0], entry[1], entry[2])
    else:
        return None
    if x_np is None or z_np is None or psi_np is None:
        return None
    if len(x_np) < 4:
        return None
    n = int(n)
    if n == 0:
        return None
    x_np = np.asarray(x_np, dtype=np.float64).reshape(-1)
    z_np = np.asarray(z_np, dtype=np.float64).reshape(-1)
    psi_np = np.asarray(psi_np, dtype=np.float64).reshape(-1)
    N = len(x_np)
    if not (len(z_np) == N and len(psi_np) == N):
        return None
    if n < 0 or n >= N:
        idx = np.arange(N, dtype=int)
        if idx.size > 1:
            np.random.shuffle(idx)
        x = torch.tensor(x_np[idx], device=device, dtype=torch.float32).view(-1, 1)
        z = torch.tensor(z_np[idx], device=device, dtype=torch.float32).view(-1, 1)
        psi_obs = torch.tensor(psi_np[idx], device=device, dtype=torch.float32).view(-1, 1)
        x = torch.clamp(x, 0.0, float(DOMAIN_L))
        zb = z_bed(x)
        zt = z_top(x)
        z = torch.max(torch.min(z, zt), zb)
        t = torch.full_like(x, float(day))
        return (x, z, t, psi_obs)
    band = float(abs(psi_band))
    front = np.where(np.abs(psi_np) <= band)[0]
    sat = np.where(psi_np > band)[0]
    unsat = np.where(psi_np < -band)[0]
    lx = None if left_x_max is None else float(left_x_max)
    lfr = float(np.clip(left_front_ratio, 0.0, 1.0))
    left_front = np.empty((0,), dtype=int)
    if lx is not None and lfr > 0.0:
        left_front = np.where((np.abs(psi_np) <= band) & (x_np <= lx))[0]
    lsr = float(np.clip(left_strip_ratio, 0.0, 1.0))
    left_strip = np.empty((0,), dtype=int)
    if lx is not None and lsr > 0.0:
        left_strip = np.where(x_np <= lx)[0]
    left_strip_pool = left_strip
    if left_strip.size > 0 and left_front.size > 0:
        left_strip_pool = np.setdiff1d(left_strip, left_front, assume_unique=False)
    fr = float(np.clip(front_ratio, 0.0, 1.0))
    sr = float(np.clip(sat_ratio, 0.0, 1.0))
    ur = max(0.0, 1.0 - fr - sr)
    n_left_front = int(round(lfr * n)) if lx is not None and lfr > 0.0 else 0
    n_left_strip = int(round(lsr * n)) if lx is not None and lsr > 0.0 else 0
    if n_left_front + n_left_strip > n:
        n_left_strip = max(0, n - n_left_front)
    n_rem = max(0, n - n_left_front - n_left_strip)
    n_front = int(round(fr * n_rem))
    n_sat = int(round(sr * n_rem))
    n_unsat = max(0, n_rem - n_front - n_sat)

    def _pick(idxs, k):
        if k <= 0:
            return np.empty((0,), dtype=int)
        if idxs.size == 0:
            return np.empty((0,), dtype=int)
        replace = bool(idxs.size < k)
        return np.random.choice(idxs, size=k, replace=replace)

    idx = np.concatenate([_pick(left_front, n_left_front), _pick(left_strip_pool, n_left_strip), _pick(front, n_front),
                          _pick(sat, n_sat), _pick(unsat, n_unsat)], axis=0)
    if idx.size < n:
        missing = n - idx.size
        idx_all = np.arange(N, dtype=int)
        idx = np.concatenate([idx, _pick(idx_all, missing)], axis=0)
    if idx.size > 1:
        np.random.shuffle(idx)
    idx = idx[:n]
    x = torch.tensor(x_np[idx], device=device, dtype=torch.float32).view(-1, 1)
    z = torch.tensor(z_np[idx], device=device, dtype=torch.float32).view(-1, 1)
    psi_obs = torch.tensor(psi_np[idx], device=device, dtype=torch.float32).view(-1, 1)
    x = torch.clamp(x, 0.0, float(DOMAIN_L))
    zb = z_bed(x)
    zt = z_top(x)
    z = torch.max(torch.min(z, zt), zb)
    t = torch.full_like(x, float(day))
    return (x, z, t, psi_obs)


def loss_data_field_fixed_t(model, cache: dict, day: int, v_val: float, n: int, *, huber_delta: float = 1.0,
                            psi_band: float = 0.5, front_ratio: float = 0.5, sat_ratio: float = 0.25,
                            left_x_max: float | None = 60.0, left_front_ratio: float = 0.25,
                            left_strip_ratio: float = 0.25):
    pack = sample_field_points_from_cache(cache, day=int(day), n=int(n), psi_band=float(psi_band),
                                          front_ratio=float(front_ratio), sat_ratio=float(sat_ratio),
                                          left_x_max=left_x_max, left_front_ratio=left_front_ratio,
                                          left_strip_ratio=left_strip_ratio)
    if pack is None:
        return None
    x, z, t, psi_obs = pack

    # 【新增】为这批数据生成统一的工况张量 v
    v = torch.full_like(x, float(v_val))

    # 【升维】传入 4 维特征！
    psi_pred = model(x, z, t, v)

    e = psi_pred - psi_obs
    d = float(huber_delta)
    if d <= 0.0:
        return torch.mean(e ** 2)
    return torch.mean(huber_per_elem(e, delta=d))


def loss_monotone_dpsidz(model, n: int, t0: float, t1: float, *, focus_line=None, end_ratio: float = 0.8,
                         bias_power: float = 1.0):
    """单调性约束：希望 dpsi/dz <= 0（否则出现不合理的向上增压）。对 v 也随机采样。"""
    x, z, t = sample_interior_day(int(n), float(t0), float(t1), focus_line=focus_line, end_ratio=float(end_ratio),
                                  bias_power=float(bias_power))
    v = float(V_MIN) + torch.rand_like(x) * (float(V_MAX) - float(V_MIN))
    psi = model(x, z, t, v)
    dpsidz = torch.autograd.grad(psi, z, grad_outputs=torch.ones_like(psi), create_graph=True, retain_graph=True)[0]
    return torch.mean(torch.relu(dpsidz) ** 2)


class RARBufferDay:
    """Residual-based Adaptive Refinement (RAR) buffer for parametric PINN.

    Stores hard interior points (x,z,t,v) with a score (|residual|) and allows
    sampling them back during PDE training.
    """

    def __init__(self, max_size: int = 20000):
        self.max_size = int(max_size)
        self.x = None
        self.z = None
        self.t = None
        self.v = None
        self.s = None

    def __len__(self) -> int:
        return 0 if self.x is None else int(self.x.shape[0])

    def add(self, x, z, t, v, score):
        # store on CPU to save GPU memory
        x = x.detach().cpu().float().view(-1, 1)
        z = z.detach().cpu().float().view(-1, 1)
        t = t.detach().cpu().float().view(-1, 1)
        v = v.detach().cpu().float().view(-1, 1)
        score = score.detach().cpu().float().view(-1, 1)

        if self.x is None:
            self.x, self.z, self.t, self.v, self.s = (x, z, t, v, score)
        else:
            self.x = torch.cat([self.x, x], dim=0)
            self.z = torch.cat([self.z, z], dim=0)
            self.t = torch.cat([self.t, t], dim=0)
            self.v = torch.cat([self.v, v], dim=0)
            self.s = torch.cat([self.s, score], dim=0)

        # keep top-k by score if exceed max_size
        if self.x.shape[0] > self.max_size:
            s_flat = self.s.view(-1)
            topk = torch.topk(s_flat, k=self.max_size, largest=True).indices
            self.x = self.x[topk]
            self.z = self.z[topk]
            self.t = self.t[topk]
            self.v = self.v[topk]
            self.s = self.s[topk]

    def sample(self, n: int):
        if self.x is None:
            return None
        n = int(n)
        if n <= 0:
            return None
        N = int(self.x.shape[0])
        if N <= 0:
            return None
        if N <= n:
            idx = torch.arange(N)
        else:
            idx = torch.randperm(N)[:n]

        x = self.x[idx].to(device).requires_grad_(True)
        z = self.z[idx].to(device).requires_grad_(True)
        t = self.t[idx].to(device).requires_grad_(True)
        v = self.v[idx].to(device).requires_grad_(True)
        return (x, z, t, v)


def update_rar_buffer_day(model, t0, t1, rar_buf: RARBufferDay, focus_line=None, candidates=6000, add=1500):
    model.eval()
    with torch.enable_grad():
        x, z, t, v = sample_interior_day_parametric(candidates, t0, t1, focus_line=focus_line, end_ratio=0.0,
                                                    bias_power=1.0, v=None, require_grad_v=True)

        res = pde_residual(model, x, z, t, v)  # <--- 传入 v
        score = res.abs().view(-1)
        k = min(int(add), score.numel())
        if k > 0:
            topk = torch.topk(score, k=k, largest=True).indices
            # 把困难点的 4 个坐标都存进去！
            rar_buf.add(x[topk], z[topk], t[topk], v[topk], score[topk].view(-1, 1))
    model.train()


def _moving_average_np(a: np.ndarray, k: int) -> np.ndarray:
    if k <= 1:
        return a
    pad = k // 2
    ap = np.pad(a, (pad, pad), mode='edge')
    w = np.ones(k, dtype=np.float64) / k
    return np.convolve(ap, w, mode='valid')


def extract_phreatic_line_from_grid_contour(X, Z, P, smooth_k=9):
    fig = plt.figure()
    try:
        ax = fig.add_subplot(111)
        cs = ax.contour(X, Z, P, levels=[0.0])
        if cs.allsegs is None or len(cs.allsegs) == 0 or len(cs.allsegs[0]) == 0:
            return None
        segs = cs.allsegs[0]
        segs = [s for s in segs if s is not None and s.shape[0] >= 10]
        if len(segs) == 0:
            return None
        vtx = max(segs, key=lambda a: a.shape[0])
        order = np.argsort(vtx[:, 0])
        x = vtx[order, 0]
        z = vtx[order, 1]
        if smooth_k > 1 and z.shape[0] >= smooth_k:
            z = _moving_average_np(z, smooth_k)
        return np.stack([x, z], axis=1)
    finally:
        plt.close(fig)


@torch.no_grad()
def vg_effective_saturation(psi: torch.Tensor) -> torch.Tensor:
    a_kpa, n, m = (VG['a_kpa'], VG['n'], VG['m'])
    beta_suc = SOFTPLUS_BETA_SUC
    suction_m = F.softplus(-psi, beta=beta_suc)
    suction_kpa = suction_m * KPA_PER_M
    Y = suction_kpa / a_kpa
    X = Y.pow(n) + 1e-12
    Se_unsat = (1.0 + X).pow(-m)
    ksat = SAT_BLEND_K
    is_sat = torch.sigmoid(ksat * psi)
    Se = (1.0 - is_sat) * Se_unsat + is_sat
    return torch.clamp(Se, 0.0, 1.0)


@torch.no_grad()
def phreatic_by_se_threshold(model, t_val, v_val: float, nx=401, nz=801, x_eps=0.5, se_level=0.99, smooth_z=7,
                             smooth_x=9, enforce_monotone: bool = True, enforce_x_monotone: bool = True,
                             anchor_endpoints=False):
    model.eval()
    xs = torch.linspace(float(x_eps), float(DOMAIN_L) - float(x_eps), int(nx), device=device).view(-1, 1)
    zw_list = []
    se_thr = float(np.clip(se_level, 0.0, 1.0))
    for xi in xs:
        xcol = xi.repeat(int(nz), 1)
        zb = z_bed(xcol[:1]).item()
        zcol = torch.linspace(zb, float(Z_TOP), int(nz), device=device).view(-1, 1)
        tcol = torch.full_like(zcol, float(t_val))
        vcol = torch.full_like(xcol, float(v_val))
        psi = model(xcol, zcol, tcol, vcol)
        Se = vg_effective_saturation(psi).squeeze(1).detach().cpu().numpy()
        z_np = zcol.squeeze(1).detach().cpu().numpy()
        Se_s = _moving_average_np(Se, int(smooth_z))
        if enforce_monotone:
            Se_s = np.minimum.accumulate(Se_s)
        if np.all(Se_s >= se_thr):
            zw_list.append(float(Z_TOP))
            continue
        if np.all(Se_s < se_thr):
            zw_list.append(float(zb))
            continue
        mask = Se_s >= se_thr
        k = int(np.max(np.where(mask)[0]))
        if k >= len(z_np) - 1:
            zw = float(Z_TOP)
        else:
            s0, s1 = (float(Se_s[k]), float(Se_s[k + 1]))
            z0, z1 = (float(z_np[k]), float(z_np[k + 1]))
            denom = s1 - s0
            if abs(denom) < 1e-12:
                zw = z0
            else:
                a = (se_thr - s0) / denom
                a = float(np.clip(a, 0.0, 1.0))
                zw = z0 + a * (z1 - z0)
        zw_list.append(float(zw))
    zw_arr = np.array(zw_list, dtype=np.float64)
    zw_arr = _moving_average_np(zw_arr, int(smooth_x))
    if enforce_x_monotone:
        zw_arr = np.maximum.accumulate(zw_arr)
    x_scan = xs.squeeze(1).cpu().numpy()
    if anchor_endpoints:
        t_tmp = torch.tensor([[float(t_val)]], device=device)
        v_tmp = torch.tensor([[float(v_val)]], device=device)
        H_left = float(Hres_of_t_v(t_tmp, v_tmp).item())
        x_all = np.concatenate([[0.0], x_scan, [float(DOMAIN_L)]])
        z_all = np.concatenate([[H_left], zw_arr, [float(H2)]])
        return (x_all, z_all)
    return (x_scan, zw_arr)


@torch.no_grad()
def phreatic_by_vertical_scan(model, t_val, v_val: float, nx=401, nz=801, x_eps=0.5, psi_eps=0.001, smooth_z=7,
                              smooth_x=9, enforce_monotone: bool = True, enforce_x_monotone: bool = True,
                              continuity_pick: bool = True, anchor_endpoints=False, psi_level: float = 0.0):
    model.eval()
    eps = float(abs(psi_eps))
    level = float(psi_level)
    xs = torch.linspace(float(x_eps), float(DOMAIN_L) - float(x_eps), int(nx), device=device).view(-1, 1)
    zw_list = []
    prev_zw = None
    for xi in xs:
        xcol = xi.repeat(int(nz), 1)
        zb = z_bed(xcol[:1]).item()
        zcol = torch.linspace(zb, float(Z_TOP), int(nz), device=device).view(-1, 1)
        tcol = torch.full_like(zcol, float(t_val))
        vcol = torch.full_like(xcol, float(v_val))
        psi = model(xcol, zcol, tcol, vcol).squeeze(1).detach().cpu().numpy()
        z_np = zcol.squeeze(1).detach().cpu().numpy()
        psi_s = _moving_average_np(psi, int(smooth_z))
        if enforce_monotone:
            psi_s = np.minimum.accumulate(psi_s)
        p = psi_s - level
        pmin = float(np.min(p))
        pmax = float(np.max(p))
        if pmin >= eps:
            prev_zw = float(Z_TOP)
            zw_list.append(float(Z_TOP))
            continue
        if pmax <= -eps:
            prev_zw = float(zb)
            zw_list.append(float(zb))
            continue
        crossings = []
        for i in range(1, len(p)):
            p0 = float(p[i - 1])
            p1 = float(p[i])
            z0 = float(z_np[i - 1])
            z1 = float(z_np[i])
            if abs(p0) <= eps:
                crossings.append(z0)
                continue
            if abs(p1) <= eps:
                crossings.append(z1)
                continue
            if p0 * p1 < 0.0:
                denom = p1 - p0
                zw = z0 - p0 * (z1 - z0) / (denom + 1e-12)
                crossings.append(float(zw))
        if len(crossings) == 0:
            idx0 = int(np.argmin(np.abs(p)))
            zw = float(z_np[idx0])
        elif continuity_pick and prev_zw is not None:
            arr = np.asarray(crossings, dtype=np.float64)
            zw = float(arr[int(np.argmin(np.abs(arr - float(prev_zw))))])
        else:
            zw = float(np.max(crossings))
        prev_zw = zw
        zw_list.append(float(zw))
    zw_arr = np.array(zw_list, dtype=np.float64)
    zw_arr = _moving_average_np(zw_arr, int(smooth_x))
    if enforce_x_monotone:
        zw_arr = np.maximum.accumulate(zw_arr)
    x_scan = xs.squeeze(1).cpu().numpy()
    if anchor_endpoints:
        t_tmp = torch.tensor([[float(t_val)]], device=device)
        v_tmp = torch.tensor([[float(v_val)]], device=device)
        H_left = float(Hres_of_t_v(t_tmp, v_tmp).item())
        x_all = np.concatenate([[0.0], x_scan, [float(DOMAIN_L)]])
        z_all = np.concatenate([[H_left], zw_arr, [float(H2)]])
        return (x_all, z_all)
    return (x_scan, zw_arr)


@torch.no_grad()
def find_left_exit_z_root_search(model, t_val: float, v_val: float, *, nz: int = 801, psi_level: float = 0.0,
                                 z_top_val: float | None = None, max_iter: int = 30):
    """Find exit point on x=0 by 1D root search in z: solve psi(0,z,t;v)=psi_level.

    Strategy:
      1) Scan z-grid, find sign-change brackets (psi-psi_level changes sign).
         Choose the *highest* bracket (largest z) and bisection-refine.
      2) If no sign-change exists, fallback to the z with minimal |psi-psi_level|.
    Returns: (z_start, z_exit, mode) where mode in {'root','closest'}.
    """
    model.eval()
    t_t = torch.tensor([[float(t_val)]], device=device, dtype=torch.float32)
    v_t = torch.tensor([[float(v_val)]], device=device, dtype=torch.float32)
    H = float(Hres_of_t_v(t_t, v_t).item())
    zb0 = float(z_bed(torch.tensor([[0.0]], device=device, dtype=torch.float32)).item())
    z_start = float(max(H, zb0))
    z_top_use = float(Z_TOP if z_top_val is None else z_top_val)

    z_grid = torch.linspace(z_start, z_top_use, int(nz), device=device, dtype=torch.float32).view(-1, 1)
    x_grid = torch.zeros_like(z_grid)
    t_grid = torch.full_like(z_grid, float(t_val))
    v_grid = torch.full_like(z_grid, float(v_val))
    psi = model(x_grid, z_grid, t_grid, v_grid).view(-1)
    s = (psi - float(psi_level)).detach().cpu().numpy()
    z_np = z_grid.view(-1).detach().cpu().numpy()

    # Find brackets where s changes sign (or hits zero)
    prod = s[:-1] * s[1:]
    idxs = np.where(prod <= 0.0)[0]
    if idxs.size > 0:
        # Choose highest bracket
        best_i = int(idxs[np.argmax(np.maximum(z_np[idxs], z_np[idxs + 1]))])
        zL, zR = float(z_np[best_i]), float(z_np[best_i + 1])
        sL, sR = float(s[best_i]), float(s[best_i + 1])

        # If one endpoint is exactly root
        if abs(sL) < 1e-12:
            return z_start, zL, 'root'
        if abs(sR) < 1e-12:
            return z_start, zR, 'root'

        # Bisection refinement
        for _ in range(int(max_iter)):
            zM = 0.5 * (zL + zR)
            xm = torch.tensor([[0.0]], device=device, dtype=torch.float32)
            zm = torch.tensor([[zM]], device=device, dtype=torch.float32)
            tm = torch.tensor([[float(t_val)]], device=device, dtype=torch.float32)
            vm = torch.tensor([[float(v_val)]], device=device, dtype=torch.float32)
            sm = float((model(xm, zm, tm, vm) - float(psi_level)).item())
            # keep bracket [zL,zR] with sign change
            if sL * sm <= 0.0:
                zR, sR = zM, sm
            else:
                zL, sL = zM, sm
            if abs(zR - zL) < 1e-3:  # 1 mm in z
                break
        return z_start, 0.5 * (zL + zR), 'root'

    # Fallback: closest to psi_level
    best = int(np.argmin(np.abs(s)))
    return z_start, float(z_np[best]), 'closest'


def predict_left_seepage_face_segment(model, t_val: float, v_val: float, *, nz: int = 801, psi_tol: float = 0.001,
                                      use_qn: bool = False, qn_tol: float = 0.0):
    """Predict left-boundary seepage-face segment [z_start, z_exit] at x=0.

    NOTE (important for GeoStudio “潜在渗流面”对比):
      - 在潜在渗流面问题里，x=0 处往往存在一段“渗流面”区间，其物理条件是 psi≈0 且外法向出流 qn>=0，
        上方则转为无流且 psi<0。
      - PINN 预测很难把 psi 精确压到 0，因此如果用严格的 psi==0 根搜索，会把出口点误判到更低处，
        导致“浸润线/出口点”出现数米误差（但实际 psi 误差可能只有 0.1~0.3m）。

    这里提供两级策略：
      1) 若 psi_tol>0：在 x=0, z∈[z_start, Z_TOP] 上扫描，取与底部连续的 |psi-psi_level|<=psi_tol 段的最高 z 作为出口点。
         （可选 use_qn=True 进一步要求 qn>=qn_tol）
      2) 若找不到连续段，则退化为原来的根搜索/closest-to-zero 策略。

    Returns (z_start, z_exit, x_seg, z_seg) where segment is vertical at x=0.
    """
    model.eval()
    t_t = torch.tensor([[float(t_val)]], device=device, dtype=torch.float32)
    v_t = torch.tensor([[float(v_val)]], device=device, dtype=torch.float32)
    H = float(Hres_of_t_v(t_t, v_t).item())
    zb0 = float(z_bed(torch.tensor([[0.0]], device=device, dtype=torch.float32)).item())
    z_start = float(max(H, zb0))

    nz = int(max(50, int(nz)))
    z_grid = torch.linspace(z_start, float(Z_TOP), nz, device=device, dtype=torch.float32).view(-1, 1)
    x_grid = torch.zeros_like(z_grid)
    t_grid = torch.full_like(z_grid, float(t_val))
    v_grid = torch.full_like(z_grid, float(v_val))

    psi_level = 0.0
    tol = float(abs(psi_tol))

    # --- evaluate psi (and optionally qn) along the left boundary line ---
    if bool(use_qn):
        with torch.enable_grad():
            xg = x_grid.detach().requires_grad_(True)
            zg = z_grid.detach().requires_grad_(True)
            tg = t_grid.detach()
            vg = v_grid.detach()
            psi = model(xg, zg, tg, vg)  # (nz,1)
            psi_x = torch.autograd.grad(psi.sum(), xg, create_graph=False, retain_graph=False)[0]
            K = K_from_table(psi.detach())
            qn = torch.clamp(K * psi_x, -CLAMP_QN, CLAMP_QN).view(-1)
        psi_np = psi.detach().view(-1).cpu().numpy()
        qn_np = qn.detach().cpu().numpy()
    else:
        with torch.no_grad():
            psi_np = model(x_grid, z_grid, t_grid, v_grid).view(-1).cpu().numpy()
        qn_np = None

    z_np = z_grid.view(-1).cpu().numpy()

    # Smooth psi a bit (helps with tiny oscillations from the network)
    try:
        psi_s = _moving_average_np(psi_np, 5)
    except Exception:
        psi_s = psi_np

    # --- Strategy 1: tolerant contiguous segment detection (recommended) ---
    if tol > 0.0 and psi_s.size >= 2:
        dev = np.abs(psi_s - float(psi_level))
        mask = dev <= tol
        if qn_np is not None:
            mask = mask & (qn_np >= float(qn_tol))

        if np.any(mask):
            idx_true = np.where(mask)[0]
            start_idx = int(idx_true[0])

            # We expect seepage face to start very close to z_start; if not, likely no seepage-face segment.
            max_start = max(2, int(0.05 * (len(z_np) - 1)))  # within first 5% of samples
            if start_idx <= max_start:
                last_good = None
                gaps = 0
                gap_allow = 2  # allow a couple of false points due to noise

                for i in range(start_idx, len(z_np)):
                    if bool(mask[i]):
                        last_good = i
                        gaps = 0
                    else:
                        gaps += 1
                        if last_good is not None and gaps > gap_allow:
                            break

                if last_good is not None:
                    z_exit = float(z_np[last_good])
                    if z_exit > z_start + 1e-6:
                        x_seg = np.array([0.0, 0.0], dtype=np.float64)
                        z_seg = np.array([float(z_start), float(z_exit)], dtype=np.float64)
                        return (float(z_start), float(z_exit), x_seg, z_seg)

    # --- Strategy 2: fallback to previous root/closest logic ---
    z_exit = float(z_start)
    if not bool(use_qn):
        # Root-search (preferred), fallback to closest-to-zero if no sign change exists.
        z_start2, z_exit2, _mode = find_left_exit_z_root_search(model, float(t_val), float(v_val), nz=int(nz),
                                                                psi_level=float(psi_level))
        z_start, z_exit = float(z_start2), float(z_exit2)
    else:
        # Use already computed arrays (psi_np, qn_np, z_np) to bracket root under qn constraint.
        s = psi_np - float(psi_level)
        mask = (qn_np >= float(qn_tol)) if qn_np is not None else np.ones_like(s, dtype=bool)
        if np.any(mask):
            prod = s[:-1] * s[1:]
            ok = mask[:-1] & mask[1:] & (prod <= 0.0)
            idxs = np.where(ok)[0]
            if idxs.size > 0:
                best_i = int(idxs[np.argmax(np.maximum(z_np[idxs], z_np[idxs + 1]))])
                z_exit = float(0.5 * (z_np[best_i] + z_np[best_i + 1]))
            else:
                cand = np.where(mask)[0]
                best = int(cand[np.argmin(np.abs(s[cand]))])
                z_exit = float(z_np[best])
        else:
            best = int(np.argmin(np.abs(s)))
            z_exit = float(z_np[best])

    if z_exit > z_start + 1e-6:
        x_seg = np.array([0.0, 0.0], dtype=np.float64)
        z_seg = np.array([float(z_start), float(z_exit)], dtype=np.float64)
    else:
        x_seg = None
        z_seg = None
    return (float(z_start), float(z_exit), x_seg, z_seg)


@torch.no_grad()
def predict_phreatic_line(model, t_val: float, v_val: float, nx=401, nz=801, method='scan', phreatic_smooth_k=9,
                          scan_smooth_z=11, scan_smooth_x=11, x_eps=0.5, psi_eps=0.001, anchor_endpoints=False,
                          psi_level: float = 0.0, se_level: float = 0.99, add_left_exit_point: bool = False,
                          left_exit_psi_tol: float | None = None, left_exit_use_qn: bool = False,
                          left_exit_qn_tol: float = 0.0, left_exit_guard: bool = True, left_exit_guard_tol: float = 1.0,
                          left_exit_override_z: float | None = None):
    method = str(method).lower().strip()
    if method in ['scan', 'psi', 'pressure']:
        x_scan, z_scan = phreatic_by_vertical_scan(model, t_val, v_val, nx=int(nx), nz=int(nz), x_eps=float(x_eps),
                                                   psi_eps=float(psi_eps), smooth_z=int(scan_smooth_z),
                                                   smooth_x=int(scan_smooth_x), enforce_monotone=True,
                                                   enforce_x_monotone=True, continuity_pick=True,
                                                   anchor_endpoints=False, psi_level=float(psi_level))
    elif method in ['se', 'sat', 'saturation']:
        x_scan, z_scan = phreatic_by_se_threshold(model, t_val, v_val, nx=int(nx), nz=int(nz), x_eps=float(x_eps),
                                                  se_level=float(se_level), smooth_z=int(scan_smooth_z),
                                                  smooth_x=int(scan_smooth_x), enforce_monotone=True,
                                                  enforce_x_monotone=True, anchor_endpoints=False)
    elif method in ['contour', 'legacy']:
        xs = torch.linspace(0.0, DOMAIN_L, int(nx), device=device).view(-1, 1)
        X_list, Z_list, P_list = ([], [], [])
        for xi in xs:
            xcol = xi.repeat(int(nz), 1)
            zb = z_bed(xcol[:1]).item()
            zcol = torch.linspace(zb, float(Z_TOP), int(nz), device=device).view(-1, 1)
            tcol = torch.full_like(zcol, float(t_val))
            vcol = torch.full_like(xcol, float(v_val))
            psi = model(xcol, zcol, tcol, vcol)
            X_list.append(xcol.detach().cpu().numpy().flatten())
            Z_list.append(zcol.detach().cpu().numpy().flatten())
            P_list.append(psi.detach().cpu().numpy().flatten())
        X = np.stack(X_list, axis=0).T
        Z = np.stack(Z_list, axis=0).T
        P = np.stack(P_list, axis=0).T
        pts = extract_phreatic_line_from_grid_contour(X, Z, P, smooth_k=int(phreatic_smooth_k))
        if pts is None:
            return (None, None)
        x_scan = pts[:, 0]
        z_scan = pts[:, 1]
        x_scan, z_scan = _clean_phreatic_xy(x_scan, z_scan, left_x_tol=1.0)
    else:
        raise ValueError(f'Unknown phreatic extraction method: {method}')
    if x_scan is None or z_scan is None:
        return (None, None)
    x_scan = np.asarray(x_scan, dtype=np.float64).reshape(-1)
    z_scan = np.asarray(z_scan, dtype=np.float64).reshape(-1)
    if bool(add_left_exit_point):
        x_seg = z_seg = None
        if left_exit_override_z is not None:
            t_t = torch.tensor([[float(t_val)]], device=device, dtype=torch.float32)
            v_t = torch.tensor([[float(v_val)]], device=device, dtype=torch.float32)
            H = float(Hres_of_t_v(t_t, v_t).item())
            zb0 = float(z_bed(torch.tensor([[0.0]], device=device, dtype=torch.float32)).item())
            z_start = float(max(H, zb0))
            z_exit = float(left_exit_override_z)
        else:
            tol = float(psi_eps if left_exit_psi_tol is None else left_exit_psi_tol)
            # For PINN outputs, enforce a practical minimum tolerance for seepage-face outlet detection
            tol = float(max(tol, 0.25))
            z_start, z_exit, x_seg, z_seg = predict_left_seepage_face_segment(model, float(t_val), float(v_val),
                                                                              nz=max(200, int(nz)), psi_tol=tol,
                                                                              use_qn=bool(left_exit_use_qn),
                                                                              qn_tol=float(left_exit_qn_tol))
        if bool(left_exit_guard) and z_scan.size >= 1:
            no_sf_seg = x_seg is None or z_seg is None or abs(float(z_exit) - float(z_start)) < 1e-06
            if no_sf_seg:
                z0 = float(z_scan[0])
                if float(z_exit) < z0 - float(left_exit_guard_tol):
                    z_exit = z0
        x_scan = np.concatenate([np.array([0.0], dtype=np.float64), x_scan], axis=0)
        z_scan = np.concatenate([np.array([z_exit], dtype=np.float64), z_scan], axis=0)
        z_scan = np.maximum.accumulate(z_scan)
    if bool(anchor_endpoints):
        if x_scan.size == 0 or float(x_scan[-1]) < float(DOMAIN_L) - 1e-09:
            x_scan = np.concatenate([x_scan, np.array([float(DOMAIN_L)], dtype=np.float64)], axis=0)
            z_scan = np.concatenate([z_scan, np.array([float(H2)], dtype=np.float64)], axis=0)
    return (x_scan, z_scan)


def _safe_line_metrics(x_pred, y_pred, x_ref, y_ref):
    import numpy as _np
    x_pred = _np.asarray(x_pred, dtype=float).reshape(-1)
    y_pred = _np.asarray(y_pred, dtype=float).reshape(-1)
    x_ref = _np.asarray(x_ref, dtype=float).reshape(-1)
    y_ref = _np.asarray(y_ref, dtype=float).reshape(-1)
    if x_pred.size < 2 or x_ref.size < 2:
        return {'mae': _np.nan, 'rmse': _np.nan, 'max_abs': _np.nan, 'r2': _np.nan, 'n': 0, 'x_min': _np.nan,
                'x_max': _np.nan}
    p_idx = _np.argsort(x_pred)
    x_pred, y_pred = (x_pred[p_idx], y_pred[p_idx])
    r_idx = _np.argsort(x_ref)
    x_ref, y_ref = (x_ref[r_idx], y_ref[r_idx])
    if _np.any(_np.diff(x_pred) == 0):
        _, uniq_idx = _np.unique(x_pred, return_index=True)
        x_pred, y_pred = (x_pred[uniq_idx], y_pred[uniq_idx])
    xmin = max(_np.min(x_pred), _np.min(x_ref))
    xmax = min(_np.max(x_pred), _np.max(x_ref))
    mask = (x_ref >= xmin) & (x_ref <= xmax)
    if mask.sum() < 2:
        return {'mae': _np.nan, 'rmse': _np.nan, 'max_abs': _np.nan, 'r2': _np.nan, 'n': int(mask.sum()),
                'x_min': float(xmin), 'x_max': float(xmax)}
    x_eval = x_ref[mask]
    y_true = y_ref[mask]
    y_hat = _np.interp(x_eval, x_pred, y_pred)
    err = y_hat - y_true
    mae = float(_np.mean(_np.abs(err)))
    rmse = float(_np.sqrt(_np.mean(err ** 2)))
    max_abs = float(_np.max(_np.abs(err)))
    ss_res = float(_np.sum((y_true - y_hat) ** 2))
    ss_tot = float(_np.sum((y_true - float(_np.mean(y_true))) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 1e-12 else _np.nan
    return {'mae': mae, 'rmse': rmse, 'max_abs': max_abs, 'r2': r2, 'n': int(mask.sum()), 'x_min': float(xmin),
            'x_max': float(xmax)}


def export_phreatic_pred_vs_true_to_excel(model, ph_cache: dict, *, day: int, v_val: float, out_xlsx: str,
                                          n_x: int = 401, n_z: int = 801, method: str = 'scan'):
    """Write a per-point phreatic comparison table (true vs predicted).

    Rows follow the *true* phreatic polyline points for the given day (after cleaning x=0 vertical segment).
    Adds columns:
      - z_true
      - z_pred (interpolated from predicted polyline)
      - err = z_pred - z_true
      - abs_err

    Returns: dict with metrics and max-error point.
    """
    day = int(day)
    if ph_cache is None or day not in ph_cache:
        return None
    x_ref, z_ref = ph_cache[day]
    x_ref = np.asarray(x_ref, dtype=float).reshape(-1)
    z_ref = np.asarray(z_ref, dtype=float).reshape(-1)
    x_ref, z_ref = _clean_phreatic_xy(x_ref, z_ref, left_x_tol=1e-3)

    xp, zp = predict_phreatic_line(model, t_val=float(day), v_val=float(v_val), nx=int(n_x), nz=int(n_z), method=method)
    if xp is None or zp is None:
        return None
    xp = np.asarray(xp, dtype=float).reshape(-1)
    zp = np.asarray(zp, dtype=float).reshape(-1)
    if xp.size < 2 or x_ref.size < 2:
        return None
    p_idx = np.argsort(xp)
    xp, zp = xp[p_idx], zp[p_idx]
    if np.any(np.diff(xp) == 0):
        xu, uidx = np.unique(xp, return_index=True)
        xp, zp = xu, zp[uidx]

    xmin = max(float(np.min(xp)), float(np.min(x_ref)))
    xmax = min(float(np.max(xp)), float(np.max(x_ref)))
    msk = (x_ref >= xmin) & (x_ref <= xmax)
    if int(np.sum(msk)) < 2:
        return None
    x_eval = x_ref[msk]
    z_true = z_ref[msk]
    z_pred = np.interp(x_eval, xp, zp)
    err = z_pred - z_true
    abs_err = np.abs(err)

    j = int(np.argmax(abs_err))
    max_info = {'x': float(x_eval[j]), 'z_true': float(z_true[j]), 'z_pred': float(z_pred[j]), 'err': float(err[j]),
                'abs_err': float(abs_err[j])}

    # Metrics consistent with _safe_line_metrics
    mae = float(np.mean(abs_err))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    max_abs = float(np.max(abs_err))
    ss_res = float(np.sum((z_true - z_pred) ** 2))
    ss_tot = float(np.sum((z_true - float(np.mean(z_true))) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 1e-12 else float('nan')

    df = pd.DataFrame({
        'day': np.full_like(x_eval, day, dtype=int),
        'x': x_eval,
        'z_true': z_true,
        'z_pred': z_pred,
        'err': err,
        'abs_err': abs_err
    })
    os.makedirs(os.path.dirname(out_xlsx), exist_ok=True)
    df.to_excel(out_xlsx, index=False)

    return {'mae': mae, 'rmse': rmse, 'max_abs': max_abs, 'r2': r2, 'n': int(x_eval.size),
            'x_min': float(xmin), 'x_max': float(xmax), **{('max_' + k): v for k, v in max_info.items()}}


def eval_phreatic_against_cache(step_model, day_index, t_eval, device_unused, ph_cache, *, v_val: float, n_x=201,
                                n_z=401, method='scan', anchor_endpoints=False, verbose=False, front_x_max=None):
    if ph_cache is None or day_index not in ph_cache:
        return None
    x_ref, y_ref = ph_cache[day_index]
    xp, yp = predict_phreatic_line(step_model, t_val=float(t_eval), v_val=float(v_val), nx=int(n_x), nz=int(n_z),
                                   method=method, anchor_endpoints=bool(anchor_endpoints))
    if xp is None or yp is None:
        return None
    if len(xp) < 2 or len(x_ref) < 2:
        return None
    metrics = _safe_line_metrics(xp, yp, x_ref, y_ref)
    if front_x_max is not None:
        try:
            fx = float(front_x_max)
            x_ref_f = np.asarray(x_ref, dtype=float).reshape(-1)
            y_ref_f = np.asarray(y_ref, dtype=float).reshape(-1)
            mask = x_ref_f <= fx
            if int(mask.sum()) >= 2:
                m_front = _safe_line_metrics(xp, yp, x_ref_f[mask], y_ref_f[mask])
            else:
                m_front = {'mae': np.nan, 'rmse': np.nan, 'max_abs': np.nan, 'r2': np.nan, 'n': int(mask.sum()),
                           'x_min': np.nan, 'x_max': np.nan}
            metrics['front_x_max'] = fx
            metrics['mae_front'] = m_front['mae']
            metrics['rmse_front'] = m_front['rmse']
            metrics['max_abs_front'] = m_front['max_abs']
            metrics['r2_front'] = m_front['r2']
            metrics['n_front'] = m_front['n']
            metrics['x_min_front'] = m_front['x_min']
            metrics['x_max_front'] = m_front['x_max']
        except Exception:
            pass
    return metrics


@torch.no_grad()
def eval_field_against_cache(model, field_cache, day_index: int, v_val: float, t_eval: float | None = None,
                             batch_size: int = 16384):
    if field_cache is None:
        return None
    d = int(day_index)
    if d not in field_cache:
        return None
    entry = field_cache[d]
    if not (isinstance(entry, (list, tuple)) and len(entry) >= 3):
        return None
    x_np, z_np, psi_np = (entry[0], entry[1], entry[2])
    if x_np is None or z_np is None or psi_np is None:
        return None
    x_np = np.asarray(x_np, dtype=np.float64).reshape(-1)
    z_np = np.asarray(z_np, dtype=np.float64).reshape(-1)
    psi_np = np.asarray(psi_np, dtype=np.float64).reshape(-1)
    N = int(x_np.size)
    if N < 2:
        return None
    if not (z_np.size == N and psi_np.size == N):
        return None
    t_val = float(d if t_eval is None else t_eval)
    sum_abs = 0.0
    sum_sq = 0.0
    max_abs = 0.0
    sum_y = 0.0
    sum_y2 = 0.0
    x_min = float(np.min(x_np))
    x_max = float(np.max(x_np))
    bs = int(max(256, batch_size))
    for i0 in range(0, N, bs):
        i1 = min(N, i0 + bs)
        xb = torch.tensor(x_np[i0:i1], device=device, dtype=torch.float32).view(-1, 1)
        zb = torch.tensor(z_np[i0:i1], device=device, dtype=torch.float32).view(-1, 1)
        tb = torch.full_like(xb, t_val)
        y_true = torch.tensor(psi_np[i0:i1], device=device, dtype=torch.float32).view(-1, 1)
        vb = torch.full_like(xb, float(v_val))
        y_pred = model(xb, zb, tb, vb)
        e = (y_pred - y_true).view(-1)
        sum_abs += float(torch.sum(torch.abs(e)).item())
        sum_sq += float(torch.sum(e * e).item())
        max_abs = max(max_abs, float(torch.max(torch.abs(e)).item()))
        yt = y_true.view(-1)
        sum_y += float(torch.sum(yt).item())
        sum_y2 += float(torch.sum(yt * yt).item())
    n = float(N)
    mae = sum_abs / n
    rmse = float(np.sqrt(sum_sq / n))
    mean_y = sum_y / n
    ss_tot = max(0.0, sum_y2 - n * mean_y ** 2)
    ss_res = sum_sq
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 1e-12 else float('nan')
    return {'mae': float(mae), 'rmse': float(rmse), 'max_abs': float(max_abs), 'r2': float(r2), 'n': int(N),
            'x_min': float(x_min), 'x_max': float(x_max)}


def compare_with_csv(step_model, csv_path, day, nx=401, nz=801, method='scan', verbose=True, front_x_max=None,
                     v_val: float = -3.0):
    ph_cache = build_phreatic_cache_from_csv(csv_path)
    if day not in ph_cache:
        if verbose:
            print(f'[VAL] day={day}: no reference line in CSV')
        return None
    metrics = eval_phreatic_against_cache(step_model, day_index=int(day), t_eval=float(day), device_unused=None,
                                          ph_cache=ph_cache, v_val=float(v_val), n_x=nx, n_z=nz, method=method,
                                          front_x_max=front_x_max)
    if metrics is None and verbose:
        print(f'[VAL] day={day}: unable to evaluate')
        return None
    if verbose:
        front_msg = ''
        if front_x_max is not None and 'mae_front' in metrics:
            front_msg = f" | FRONT(x<=%g) n={metrics.get('n_front', 0)} MAE={metrics.get('mae_front', float('nan')):.4e} RMSE={metrics.get('rmse_front', float('nan')):.4e} MAX={metrics.get('max_abs_front', float('nan')):.4e} R2={metrics.get('r2_front', float('nan')):.4f}" % metrics.get(
                'front_x_max', front_x_max)
        print(
            f"[VAL] day={day} n={metrics['n']} x∈[{metrics['x_min']:.2f},{metrics['x_max']:.2f}] MAE={metrics['mae']:.4e} RMSE={metrics['rmse']:.4e} MAX={metrics['max_abs']:.4e} R2={metrics['r2']:.4f}" + front_msg)
    return metrics


def validate_over_days(step_model, csv_path, days=None, nx=401, nz=801, method='scan', out_csv=None, verbose=True,
                       front_x_max=None, v_val: float = -3.0):
    ph_cache = build_phreatic_cache_from_csv(csv_path)
    if days is None:
        days = sorted(ph_cache.keys())
    rows = []
    for d in days:
        metrics = eval_phreatic_against_cache(step_model, day_index=int(d), t_eval=float(d), device_unused=None,
                                              ph_cache=ph_cache, n_x=nx, n_z=nz, method=method, front_x_max=front_x_max,
                                              v_val=float(v_val))
        if metrics is None:
            continue
        row = {'day': int(d), **metrics}
        rows.append(row)
        if verbose:
            print(
                f"[VAL] day={int(d):3d} MAE={metrics['mae']:.4e} RMSE={metrics['rmse']:.4e} MAX={metrics['max_abs']:.4e} R2={metrics['r2']:.4f} (n={metrics['n']})" + (
                    f" | FRONT(x<=%g) MAE={metrics.get('mae_front', float('nan')):.4e} (n={metrics.get('n_front', 0)})" % metrics.get(
                        'front_x_max', front_x_max) if front_x_max is not None and 'mae_front' in metrics else ''))
    df = pd.DataFrame(rows)
    if out_csv is not None:
        df.to_csv(out_csv, index=False)
    return df


def plot_cloud_and_phreatic(model, t_val=25.0, v_val: float = -3.0, nx=240, nz=120, method='scan', true_line=None, *,
                            true_style: str = 'both', true_stride=5, true_max_points=800, true_alpha: float = 1.0,
                            true_color: str = 'k', true_linewidth: float = 2.4, true_marker_size: int = 10,
                            pred_alpha=0.85, add_se_line: bool = False, se_level: float = 0.99,
                            add_scan_line: bool = False, psi_level: float = 0.0, add_left_seepage_face: bool = True,
                            true_seepage_face: dict | None = None, left_seepage_psi_tol: float | None = None,
                            save_path=None, show=True, dpi=200):
    model.eval()
    with torch.no_grad():
        xs = torch.linspace(0.0, DOMAIN_L, int(nx), device=device).view(-1, 1)
        X_list, Z_list, P_list = ([], [], [])
        for xi in xs:
            xcol = xi.repeat(int(nz), 1)
            zb = z_bed(xcol[:1]).item()
            zcol = torch.linspace(zb, Z_TOP, int(nz), device=device).view(-1, 1)
            tcol = torch.full_like(zcol, float(t_val))
            vcol = torch.full_like(xcol, float(v_val))
            psi = model(xcol, zcol, tcol, vcol)
            X_list.append(xcol.cpu().numpy().flatten())
            Z_list.append(zcol.cpu().numpy().flatten())
            P_list.append(psi.cpu().numpy().flatten())
    X = np.stack(X_list, axis=0).T
    Z = np.stack(Z_list, axis=0).T
    P = np.stack(P_list, axis=0).T
    method0 = str(method).lower().strip()
    xp_main, zp_main = predict_phreatic_line(model, t_val=float(t_val), v_val=float(v_val), nx=401, nz=801,
                                             method=method0, psi_level=float(psi_level), se_level=float(se_level),
                                             add_left_exit_point=True,   # [修改] 开启前缘锚点
                                             left_exit_use_qn=True,     # [修改] 联合 qn 判断
                                             left_exit_qn_tol=0.0,
                                             left_exit_guard=True)
    xp_se = zp_se = None
    if bool(add_se_line) and method0 not in ['se', 'sat', 'saturation']:
        xp_se, zp_se = predict_phreatic_line(model, t_val=float(t_val), v_val=float(v_val), nx=401, nz=801, method='se',
                                             se_level=float(se_level))
    xp_scan = zp_scan = None
    if bool(add_scan_line) and method0 not in ['scan', 'psi', 'pressure']:
        xp_scan, zp_scan = predict_phreatic_line(model, t_val=float(t_val), v_val=float(v_val), nx=401, nz=801,
                                                 method='scan', psi_level=float(psi_level))
    x_sf = z_sf = None
    z_start_sf = z_exit_sf = None
    if bool(add_left_seepage_face):
        tol_sf = float(0.001 if left_seepage_psi_tol is None else left_seepage_psi_tol)
        z_start_sf, z_exit_sf, x_sf, z_sf = predict_left_seepage_face_segment(model, float(t_val), float(v_val), nz=801,
                                                                              psi_tol=tol_sf, use_qn=True, qn_tol=0.0)  # [修改] 开启 qn 联合判断
    plt.figure(figsize=(12, 5))
    levels = np.linspace(np.min(P), np.max(P), 80)
    cf = plt.contourf(X, Z, P, levels=levels, cmap='jet', extend='both')
    plt.colorbar(cf, label='Pressure head psi (m)')
    if bool(add_left_seepage_face) and x_sf is not None and (z_sf is not None):
        plt.plot(x_sf, z_sf, color='c', linewidth=3, linestyle=':', alpha=0.9,
                 label='Predicted seepage-face (x=0, psi≈0)', zorder=7)
    if true_seepage_face is not None:
        try:
            if isinstance(true_seepage_face, dict):
                x0r = float(true_seepage_face.get('x0', 0.0))
                zminr = float(true_seepage_face.get('zmin', float('nan')))
                zmaxr = float(true_seepage_face.get('zmax', float('nan')))
                if np.isfinite(zminr) and np.isfinite(zmaxr) and (zmaxr > zminr + 1e-06):
                    z0r = float(zminr)
                    if z_start_sf is not None:
                        z0r = float(max(z0r, float(z_start_sf)))
                    plt.plot([x0r, x0r], [z0r, zmaxr], color='k', linewidth=2, linestyle=':', alpha=0.9,
                             label='Simulated seepage-face (x≈0)', zorder=7)
            elif isinstance(true_seepage_face, (list, tuple)):
                arr = list(true_seepage_face)
                if len(arr) == 2:
                    z0r, z1r = (float(arr[0]), float(arr[1]))
                    if np.isfinite(z0r) and np.isfinite(z1r) and (z1r > z0r + 1e-06):
                        plt.plot([0.0, 0.0], [z0r, z1r], color='k', linewidth=2, linestyle=':', alpha=0.9,
                                 label='Simulated seepage-face (x≈0)', zorder=7)
                elif len(arr) >= 3:
                    x0r = float(arr[0])
                    z0r = float(arr[1])
                    z1r = float(arr[2])
                    if np.isfinite(x0r) and np.isfinite(z0r) and np.isfinite(z1r) and (z1r > z0r + 1e-06):
                        plt.plot([x0r, x0r], [z0r, z1r], color='k', linewidth=2, linestyle=':', alpha=0.9,
                                 label='Simulated seepage-face (x≈0)', zorder=7)
        except Exception:
            pass
    if true_line is not None:
        xs_true, zs_true = true_line
        xs_true = np.asarray(xs_true, dtype=float).reshape(-1)
        zs_true = np.asarray(zs_true, dtype=float).reshape(-1)
        if xs_true.size == zs_true.size and xs_true.size > 1:
            order = np.argsort(xs_true)
            xs_true = xs_true[order]
            zs_true = zs_true[order]
        xs_true, zs_true = _clean_phreatic_xy(xs_true, zs_true, left_x_tol=1e-3)

        # --- compute max vertical error against predicted phreatic (for annotation) ---
        try:
            if xp_main is not None and zp_main is not None and xs_true.size > 1:
                _xp = np.asarray(xp_main, dtype=float).reshape(-1)
                _zp = np.asarray(zp_main, dtype=float).reshape(-1)
                if _xp.size == _zp.size and _xp.size > 2:
                    _ordp = np.argsort(_xp)
                    _xp, _zp = _xp[_ordp], _zp[_ordp]
                    if np.any(np.diff(_xp) == 0):
                        _xu, _uidx = np.unique(_xp, return_index=True)
                        _xp, _zp = _xu, _zp[_uidx]
                    xmin = max(float(np.min(_xp)), float(np.min(xs_true)))
                    xmax = min(float(np.max(_xp)), float(np.max(xs_true)))
                    msk = (xs_true >= xmin) & (xs_true <= xmax)
                    if int(np.sum(msk)) >= 2:
                        x_eval = xs_true[msk]
                        z_true_eval = zs_true[msk]
                        z_pred_eval = np.interp(x_eval, _xp, _zp)
                        err = z_pred_eval - z_true_eval
                        j = int(np.argmax(np.abs(err)))
                        x_m = float(x_eval[j]);
                        z_t = float(z_true_eval[j]);
                        z_p = float(z_pred_eval[j]);
                        e_m = float(err[j])
                        # mark on figure: vertical segment + star + text
                        plt.plot([x_m, x_m], [z_t, z_p], color='w', linewidth=2.0, alpha=0.9, zorder=9)
                        plt.plot([x_m, x_m], [z_t, z_p], color='k', linewidth=1.0, alpha=0.65, zorder=9)
                        plt.scatter([x_m], [0.5 * (z_t + z_p)], c='m', s=120, marker='*', zorder=10)
                        plt.text(x_m + 8.0, max(z_t, z_p) + 2.0,
                                 f"max|Δz|={abs(e_m):.2f} m",
                                 color='m', fontsize=10,
                                 bbox=dict(facecolor='white', alpha=0.75, edgecolor='none', pad=2.0),
                                 zorder=10)
        except Exception:
            pass

        xs_true, zs_true = _resample_uniform_x(xs_true, zs_true, n=401)
        stride = max(1, int(true_stride))
        xs_true = xs_true[::stride]
        zs_true = zs_true[::stride]
        if true_max_points is not None and xs_true.size > int(true_max_points):
            idx = np.linspace(0, xs_true.size - 1, int(true_max_points)).astype(int)
            xs_true = xs_true[idx]
            zs_true = zs_true[idx]
        st = str(true_style).lower().strip()
        if st in ['line', 'l', 'lines', 'curve', 'curves', 'both', 'lb']:
            lab_true = 'True phreatic'
            plt.plot(xs_true, zs_true, color=str(true_color), linewidth=float(true_linewidth), linestyle=':',
                     alpha=float(true_alpha), label=lab_true, zorder=6)
        if st in ['scatter', 's', 'point', 'points', 'dot', 'dots', 'both', 'sb']:
            lab_pts = 'True phreatic (sampled)' if st not in ['line', 'l', 'lines', 'curve', 'curves'] else None
            plt.scatter(xs_true, zs_true, s=int(true_marker_size), c=str(true_color), marker='o',
                        alpha=float(true_alpha), label=None if st == 'both' else lab_pts, zorder=6)
    if xp_main is not None and zp_main is not None:
        if method0 in ['scan', 'psi', 'pressure']:
            lab = f'Predicted phreatic (psi={float(psi_level):g})'
            col = 'r'
            ls = '-'
        elif method0 in ['se', 'sat', 'saturation']:
            lab = f'Predicted phreatic (Se≥{float(se_level):.2f})'
            col = 'm'
            ls = '-'
        else:
            lab = f'Predicted phreatic ({method0})'
            col = 'r'
            ls = '-'
        plt.plot(xp_main, zp_main, color=col, linewidth=2.6, linestyle=ls, alpha=float(pred_alpha), label=lab, zorder=5)
    if xp_se is not None and zp_se is not None:
        plt.plot(xp_se, zp_se, color='m', linewidth=2, linestyle='--', alpha=0.9,
                 label=f'Predicted phreatic (Se≥{float(se_level):.2f})', zorder=5)
    if xp_scan is not None and zp_scan is not None:
        plt.plot(xp_scan, zp_scan, color='r', linewidth=2, linestyle='--', alpha=0.9,
                 label=f'Predicted phreatic (psi={float(psi_level):g})', zorder=5)
    plt.xlabel('x (m)')
    plt.ylabel('z (m)')
    plt.legend()
    plt.tight_layout()
    if save_path is not None:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=int(dpi))
    if show:
        plt.show()
    else:
        plt.close()


def export_predicted_phreatic_to_excel(model, day: int, v_val: float, x_ref, out_path: str, *, method: str = 'scan',
                                       nx_pred: int = 600, nz_pred: int = 240, smooth_k: int = 7):
    x_ref = np.asarray(x_ref, dtype=float).reshape(-1)
    xs_pred, zs_pred = predict_phreatic_line(model, float(day), float(v_val), nx=nx_pred, nz=nz_pred, method=method,
                                             scan_smooth_z=smooth_k, scan_smooth_x=smooth_k, phreatic_smooth_k=smooth_k)
    xs_pred = np.asarray(xs_pred, dtype=float).reshape(-1)
    zs_pred = np.asarray(zs_pred, dtype=float).reshape(-1)
    order = np.argsort(xs_pred)
    xs_pred, zs_pred = (xs_pred[order], zs_pred[order])
    xs_u, idx = np.unique(xs_pred, return_index=True)
    zs_u = zs_pred[idx]
    y_pred = np.interp(x_ref, xs_u, zs_u, left=np.nan, right=np.nan)
    day_col = f'DAY{int(day)}'
    df = pd.DataFrame({day_col: np.full_like(x_ref, int(day), dtype=int), 'x': x_ref, 'y': y_pred})
    df.to_excel(out_path, index=False)
    return df


# =====================================================================
# [新增] 预测工况评估工具：追加 Excel 预测列 + 读取真值浸润线
# =====================================================================
def infer_day_from_filename(name: str) -> int | None:
    s = os.path.basename(str(name))
    m = re.search(r'(?:day|DAY|Day)\s*([0-9]+)', s)
    if m:
        try:
            return int(m.group(1))
        except Exception:
            return None
    m2 = re.search(r'([0-9]+)\s*(?:d|D)\b', s)
    if m2:
        try:
            return int(m2.group(1))
        except Exception:
            return None
    return None


def find_day_excel(folder: str, day: int, *, day_regex: str = r'day\s*([0-9]+)') -> str | None:
    if folder is None or (not os.path.isdir(folder)):
        return None
    day = int(day)
    cands = []
    for p in glob.glob(os.path.join(folder, '*.xlsx')):
        bn = os.path.basename(p)
        m = re.search(day_regex, bn, flags=re.IGNORECASE)
        if m:
            try:
                if int(m.group(1)) == day:
                    return p
            except Exception:
                pass
        d2 = infer_day_from_filename(bn)
        if d2 is not None and int(d2) == day:
            cands.append(p)
    if len(cands) > 0:
        return sorted(cands)[0]
    return None


def _pick_col(df: pd.DataFrame, candidates: list[str]) -> str | None:
    cols = {str(c).strip().lower(): c for c in df.columns}
    for c in candidates:
        key = str(c).strip().lower()
        if key in cols:
            return cols[key]
    # 宽松匹配
    for c in df.columns:
        lc = str(c).strip().lower()
        for pat in candidates:
            if str(pat).strip().lower() in lc:
                return c
    return None


@torch.no_grad()
def append_pinn_prediction_to_pressure_head_excel(model, in_xlsx: str, out_xlsx: str, *, day: int, v_val: float,
                                                  sheet_name=0,
                                                  pred_col: str = 'PINN_Prediction', err_col: str = 'Absolute_Error',
                                                  write_abs_error: bool = False, batch_size: int = 16384) -> dict:
    """读取原始压力水头 Excel，在末尾追加 PINN 预测列（以及可选误差列），并保存为新 Excel。
    返回：包含 out_xlsx、点数、以及 MAE/RMSE/MAX/R2 等评估指标（若有真值列）。
    """
    if not os.path.exists(in_xlsx):
        raise FileNotFoundError(in_xlsx)
    df = pd.read_excel(in_xlsx, sheet_name=sheet_name)
    x_col = _pick_col(df, ['x_m', 'x', 'x(m)', 'x (m)', 'X'])
    z_col = _pick_col(df, ['y_m', 'y', 'z', 'z_m', 'y(m)', 'y (m)', 'z (m)', 'Z', 'Y'])
    psi_true_col = _pick_col(df, ['pressure_head', 'pressure head', 'psi', 'phead', 'pressure'])
    if x_col is None or z_col is None:
        raise ValueError(f'Cannot find x/z columns in {in_xlsx}. Columns={list(df.columns)}')
    x = df[x_col].to_numpy(dtype=float).reshape(-1)
    z = df[z_col].to_numpy(dtype=float).reshape(-1)
    n = int(x.size)
    pred = np.empty_like(x, dtype=float)
    model.eval()
    for i0 in range(0, n, int(batch_size)):
        i1 = min(n, i0 + int(batch_size))
        xt = torch.tensor(x[i0:i1], device=device, dtype=torch.float32).view(-1, 1)
        zt = torch.tensor(z[i0:i1], device=device, dtype=torch.float32).view(-1, 1)
        tt = torch.full_like(xt, float(day))
        vt = torch.full_like(xt, float(v_val))
        pt = model(xt, zt, tt, vt).detach().cpu().numpy().reshape(-1)
        pred[i0:i1] = pt
    df[pred_col] = pred
    metrics = {'in_xlsx': str(in_xlsx), 'out_xlsx': str(out_xlsx), 'day': int(day), 'v': float(v_val), 'n': int(n)}
    if psi_true_col is not None:
        y = df[psi_true_col].to_numpy(dtype=float).reshape(-1)
        err = pred - y
        if write_abs_error:
            df[err_col] = np.abs(err)
        else:
            signed_col = "Signed_Error" if err_col == "Absolute_Error" else err_col
            df[signed_col] = err
        mae = float(np.mean(np.abs(err)))
        rmse = float(np.sqrt(np.mean(err ** 2)))
        max_abs = float(np.max(np.abs(err)))
        yy = y - float(np.mean(y))
        ss_tot = float(np.sum(yy ** 2))
        ss_res = float(np.sum(err ** 2))
        r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 1e-12 else float('nan')
        metrics.update({'mae': mae, 'rmse': rmse, 'max_abs': max_abs, 'r2': r2, 'psi_true_col': str(psi_true_col)})
    os.makedirs(os.path.dirname(out_xlsx), exist_ok=True)
    df.to_excel(out_xlsx, index=False)
    return metrics


def build_phreatic_cache_from_table(path: str) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """从 CSV/XLSX 读取真值浸润线：返回 {day: (x_array, z_array)}。
    支持两类输入：
      1) 单文件包含 day 列（推荐）
      2) 单文件不含 day：则从文件名推断 day（如 Day10.xlsx）
    """
    if path is None:
        return {}
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    ext = os.path.splitext(path)[1].lower()
    if ext == '.csv':
        df = pd.read_csv(path)
    elif ext in ['.xlsx', '.xls']:
        df = pd.read_excel(path, sheet_name=0)
    else:
        raise ValueError(f'Unsupported phreatic file: {path}')
    x_col = _pick_col(df, ['x', 'x_m', 'x (m)', 'x(m)', 'X'])
    z_col = _pick_col(df, ['y', 'y_m', 'z', 'z_m', 'y (m)', 'z (m)', 'Y', 'Z'])
    day_col = _pick_col(df, ['day', 'DAY', 'Day', 't', 'time', 'Time', 'day_index', 'dayid', '天', '日期'])
    if x_col is None or z_col is None:
        raise ValueError(f'Cannot find x/z in phreatic file: {path}. Columns={list(df.columns)}')
    if day_col is None:
        d0 = infer_day_from_filename(path)
        if d0 is None:
            d0 = 0
        df['_day_'] = int(d0)
        day_col = '_day_'
    cache = {}
    for d, g in df.groupby(day_col):
        dd = _parse_day_value(d)
        if dd is None:
            continue
        xs = g[x_col].to_numpy(dtype=float).reshape(-1)
        zs = g[z_col].to_numpy(dtype=float).reshape(-1)
        if xs.size < 2:
            continue
        xs, zs = _clean_phreatic_xy(xs, zs, left_x_tol=1e-3)
        if xs.size < 2:
            continue
        order = np.argsort(xs)
        xs = xs[order]
        zs = zs[order]
        cache[int(dd)] = (xs, zs)
    return cache


def _parse_v_from_name(name: str) -> float | None:
    """Parse drawdown rate from file/folder name; return negative v."""
    if name is None:
        return None
    s = str(name)
    m = re.search(r'下降\s*([0-9]+(?:\.[0-9]+)?)\s*m', s)
    if m is None:
        m = re.search(r'([0-9]+(?:\.[0-9]+)?)\s*m\s*/\s*d', s, flags=re.IGNORECASE)
    if m is None:
        m = re.search(r'([0-9]+(?:\.[0-9]+)?)\s*m\s*d', s, flags=re.IGNORECASE)
    if m is None:
        m = re.search(r'下降\s*([0-9]+(?:\.[0-9]+)?)', s)
    if m is None:
        return None
    try:
        return -float(m.group(1))
    except Exception:
        return None


def build_phreatic_cache_multi_from_folder(phreatic_root_dir: str, *, restrict_vs: list[float] | None = None,
                                           verbose: bool = True) -> dict[
    float, dict[int, tuple[np.ndarray, np.ndarray]]]:
    """Build {v: {day: (x,z)}} from a folder (recursive)."""
    if phreatic_root_dir is None:
        return {}
    if not os.path.isdir(phreatic_root_dir):
        raise FileNotFoundError(phreatic_root_dir)
    files = []
    for pat in ['**/*.csv', '**/*.xlsx', '**/*.xls']:
        files.extend(glob.glob(os.path.join(phreatic_root_dir, pat), recursive=True))
    restrict_set = None
    if restrict_vs is not None:
        restrict_set = set(float(x) for x in restrict_vs)
    ph = {}
    n_used = 0
    n_skipped = 0
    for fp in sorted(files):
        base = os.path.basename(fp)
        parent = os.path.basename(os.path.dirname(fp))
        v = _parse_v_from_name(base) or _parse_v_from_name(parent)
        if v is None:
            n_skipped += 1
            continue
        if restrict_set is not None and float(v) not in restrict_set:
            n_skipped += 1
            continue
        try:
            day_cache = build_phreatic_cache_from_table(fp)
        except Exception as e:
            if verbose:
                print(f'[WARN] Skip phreatic file (parse failed): {fp}  err={e}')
            n_skipped += 1
            continue
        if not day_cache:
            n_skipped += 1
            continue
        ph.setdefault(float(v), {})
        for d, (xs, zs) in day_cache.items():
            ph[float(v)][int(d)] = (np.asarray(xs, dtype=float).reshape(-1), np.asarray(zs, dtype=float).reshape(-1))
        n_used += 1
    if verbose:
        vs = sorted(ph.keys())
        tot_days = int(sum(len(ph[vv]) for vv in ph))
        print(
            f'[INFO] Phreatic multi-cache built from folder: V={len(vs)} file_used={n_used} file_skipped={n_skipped} total_day_entries={tot_days}')
        if len(vs) > 0:
            print('[INFO] Phreatic Vs:', vs)
    return ph


def auto_find_case_dir(parent_dir: str, v_val: float) -> str | None:
    """在 parent_dir 下自动寻找包含 |v| 字符串的子文件夹，用于你把预测工况数据放在同一训练根目录下的场景。"""
    if parent_dir is None or (not os.path.isdir(parent_dir)):
        return None
    key = f'{abs(float(v_val)):g}'
    cands = [p for p in glob.glob(os.path.join(parent_dir, f'*{key}*')) if os.path.isdir(p)]
    if len(cands) == 0:
        return None
    cands = sorted(cands, key=lambda p: len(os.path.basename(p)))
    return cands[0]


def auto_build_multi_v_paths(parent_dir: str,
                             dir_regex: str = r'库水位下降\s*([0-9]+(?:\.[0-9]+)?)\s*md',
                             *,
                             recursive: bool = False,
                             v_min: float | None = None,
                             v_max: float | None = None,
                             include_vs: list[float] | None = None,
                             exclude_vs: list[float] | None = None) -> dict[float, str]:
    """Auto-scan case directories and build {v: case_dir}.
    Parse folder name by dir_regex to get |v| (positive), then return v = -|v|.
    """
    if parent_dir is None or (not os.path.isdir(parent_dir)):
        return {}
    rx = re.compile(str(dir_regex))
    patt = os.path.join(parent_dir, '**') if bool(recursive) else os.path.join(parent_dir, '*')
    dirs = [p for p in glob.glob(patt, recursive=bool(recursive)) if os.path.isdir(p)]
    out: dict[float, str] = {}

    def _in_list(vv: float, arr: list[float] | None) -> bool:
        if arr is None:
            return True
        for a in arr:
            if abs(float(vv) - float(a)) <= 1e-6:
                return True
        return False

    def _in_exclude(vv: float, arr: list[float] | None) -> bool:
        if arr is None:
            return False
        for a in arr:
            if abs(float(vv) - float(a)) <= 1e-6:
                return True
        return False

    for d in dirs:
        name = os.path.basename(d)
        m = rx.search(name)
        if m is None:
            continue
        try:
            mag = float(m.group(1))
        except Exception:
            continue
        v = -abs(float(mag))
        if v_min is not None and v < float(v_min) - 1e-9:
            continue
        if v_max is not None and v > float(v_max) + 1e-9:
            continue
        if (include_vs is not None) and (not _in_list(v, include_vs)):
            continue
        if _in_exclude(v, exclude_vs):
            continue
        if (v not in out) or (len(name) < len(os.path.basename(out[v]))):
            out[float(v)] = d
    return dict(sorted(out.items(), key=lambda kv: kv[0]))


class ReLoBRaLo:
    """Relative Loss Balancing with Random Lookback (ReLoBRaLo).
    Paper eq.(11): https://arxiv.org/pdf/2110.09813
    This class returns non-negative weights (sum=m) for m loss components.
    Notes:
      - We compute weights from *detached* loss values (no grad through weights).
      - rho_prob = E[rho] in the paper (choose close to 1, e.g. 0.99~0.9999).
      - Optional clamp/projection: keep λ in [lam_min, lam_max] while preserving sum(λ)=m.
    """

    def __init__(self, num_losses: int, *, alpha: float = 0.999, rho_prob: float = 0.999, tau: float = 1.0,
                 eps: float = 1e-8, lam_min: float | None = 0.2, lam_max: float | None = 5.0,
                 device=None, dtype=torch.float32):
        self.m = int(num_losses)
        self.alpha = float(alpha)
        self.rho_prob = float(rho_prob)
        self.tau = float(tau)
        self.eps = float(eps)
        self.lam_min = (None if lam_min is None else float(lam_min))
        self.lam_max = (None if lam_max is None else float(lam_max))
        self.device = device if device is not None else torch.device('cpu')
        self.dtype = dtype
        self.step = 0
        self.L0 = None
        self.Lprev = None
        self.lmbda = None

    def _hat(self, L: torch.Tensor, Lref: torch.Tensor) -> torch.Tensor:
        L = torch.clamp(L, min=self.eps)
        Lref = torch.clamp(Lref, min=self.eps)
        s = L / (self.tau * Lref)
        s = s - torch.max(s)
        w = torch.exp(s)
        return float(self.m) * w / (torch.sum(w) + self.eps)

    def _project_bounded_simplex(self, lam: torch.Tensor) -> torch.Tensor:
        lo, hi = (self.lam_min, self.lam_max)
        if lo is None or hi is None:
            return lam
        lo = float(lo)
        hi = float(hi)
        if not (hi > lo):
            return lam
        total = float(self.m)
        w = lam.clone()
        w = torch.where(torch.isfinite(w), w, torch.ones_like(w))
        w = torch.clamp(w, lo, hi)
        # Iterative water-filling to satisfy sum(w)=total under bounds.
        for _ in range(64):
            diff = total - float(torch.sum(w).item())
            if abs(diff) <= 1e-6:
                break
            if diff > 0.0:
                mask = w < (hi - 1e-12)
            else:
                mask = w > (lo + 1e-12)
            nfree = int(mask.sum().item())
            if nfree <= 0:
                break
            w[mask] = w[mask] + diff / float(nfree)
            w = torch.clamp(w, lo, hi)
        return w

    @torch.no_grad()
    def weights(self, losses_detached: torch.Tensor) -> torch.Tensor:
        L = losses_detached.to(device=self.device, dtype=self.dtype).view(-1)
        if L.numel() != self.m:
            raise ValueError(f'ReLoBRaLo expected {self.m} losses, got {L.numel()}.')
        if self.step == 0 or self.L0 is None or self.Lprev is None or self.lmbda is None:
            self.L0 = L.clone()
            self.Lprev = L.clone()
            self.lmbda = torch.ones(self.m, device=self.device, dtype=self.dtype)
            self.lmbda = self._project_bounded_simplex(self.lmbda)
            self.step = 1
            return self.lmbda.clone()
        lam_hat_prev = self._hat(L, self.Lprev)
        lam_hat_0 = self._hat(L, self.L0)
        rho = float(torch.bernoulli(torch.tensor([self.rho_prob], device=self.device, dtype=self.dtype)).item())
        lam_mix = rho * self.lmbda + (1.0 - rho) * lam_hat_0
        lam = self.alpha * lam_mix + (1.0 - self.alpha) * lam_hat_prev
        lam = self._project_bounded_simplex(lam)
        self.Lprev = L.clone()
        self.lmbda = lam.clone()
        self.step += 1
        return lam.clone()


def train_spacetime_causal(*, epochs: int = 20000, lr: float = 0.0003, lr_stage1_epoch: int | None = None,
                           lr_stage2_epoch: int | None = None, lr_stage1: float | None = None,
                           lr_stage2: float | None = None, n_pde: int = 4000, n_bc: int = 1024,
                           t_cap_start: float | None = 1.0, t_cap_ramp_epochs: int = 6000,
                           end_ratio_final: float = 0.35,
                           end_weight_power_final: float = 2.0, bias_power_start: float = 2.0,
                           pde_ramp_epochs: int = 3000, pde_min_fac: float = 0.15,
                           data_delay_epochs: int = 0, data_ramp_epochs: int = 0, data_min_fac: float = 1.0,
                           seep_delay_epochs: int = 800, seep_ramp_epochs: int = 4000,
                           seep_min_fac: float = 0.15, w_pde: float = 1.0, w_leftD: float = 20.0, w_seep: float = 10.0,
                           w_bed: float = 2.0, w_top: float = 2.0,
                           bed_hotspot_ratio: float = BED_HOT_RATIO, bed_hotspot_xmin: float = BED_HOT_XMIN,
                           bed_hotspot_xmax: float = BED_HOT_XMAX, bed_fast_v_power: float = BED_FAST_V_POWER,
                           bed_anchor_ratio: float = BED_ANCHOR_RATIO,
                           bed_out_topk_frac: float = 0.10, bed_out_topk_w: float = 8.0,
                           bed_out_int_w: float = 5.0, bed_out_hot_w: float = 3.0, bed_out_stab_w: float = BED_STAB_W,
                           w_data: float = 10.0, w_field: float = 50.0,
                           w_ic: float = 1.0, n_ic: int = 512,
                           w_mono: float = 0.0, w_wl: float = 0.0, n_wl: int = 512, wl_x_max: float = 0.0,
                           wl_x_decay: float = 0.5, w_wl_band: float = 0.0, n_wl_band: int = 2048,
                           wl_z_band: float = 2.0, wl_eps: float = 0.25, wl_band_ramp_epochs: int = 1000,
                           phreatic_csv_path: str | None = None, phreatic_root_dir: str | None = None,
                           phreatic_restrict_vs: list[float] | None = None, phreatic_vs_per_epoch: int = 1,
                           phreatic_days_per_v: int = 1, phreatic_single_v: float | None = None,
                           preloaded_phreatic_cache: dict | None = None, use_data_constraint: bool = False,
                           n_data: int = 1024, data_days_per_epoch: int = 1, phreatic_left_x_max: float | None = 10.0,
                           phreatic_left_ratio: float = 0.7, phreatic_force_front_k: int = 8,
                           w_seepface_dir: float = 15.0, n_seepface_dir: int = 512, seepface_qn_tol: float = 0.0,
                           seepface_add_no_flow_above: bool = True, seepface_n_above: int = 256,
                           field_csv_path: str | None = None, field_xlsx_path: str | None = None,
                           field_xlsx_sheet: int | str = 0, field_excel_day_regex: str = 'day\\s*([0-9]+)',
                           field_value_is_total_head: bool = False, field_value_is_kpa: bool = False,
                           use_field_constraint: bool = False, field_vs_per_epoch: int = 0, n_field: int = 4096,
                           field_days_per_epoch: int = 1,
                           field_huber_delta: float = 0.0, field_psi_band: float = 0.5, field_front_ratio: float = 0.5,
                           field_sat_ratio: float = 0.25, field_left_x_max: float | None = 60.0,
                           field_left_front_ratio: float = 0.25, field_left_strip_ratio: float = 0.25,
                           mono_n: int = 1024, use_rar: bool = True, rar_update_every: int = 250,
                           rar_warmup_epochs: int = 800, rar_candidates: int = 8000, rar_add: int = 1000,
                           rar_ratio_max: float = 0.2, rar_freeze_epoch: int | None = None,
                           ckpt_dir: str = 'checkpoints_route1', best_eval_every: int = 300, val_mode: str = 'field',
                           val_days: list[int] | None = None,
                           val_progress_fracs: tuple[float, ...] | list[float] | None = (0.1, 0.5, 0.9),
                           val_equal_weight_by_v: bool = True, front_x_max: float | None = None,
                           use_relobralo: bool = True, relobralo_alpha: float = 0.999,
                           relobralo_rho: float = 0.999, relobralo_tau: float = 1.0, relobralo_eps: float = 1e-8,
                           relobralo_warmup: int = 0, relobralo_print_every: int = 100, w_vsmooth: float = 0.0,
                           n_vsmooth: int = 512, vsmooth_mode: str = 'curvature', vsmooth_start_epoch: int = 0,
                           preloaded_field_cache: dict = None, preloaded_val_field_cache: dict = None):
    # ------------------ 新增的拦截代码 ------------------
    field_cache = None
    eval_field_cache = None
    if preloaded_field_cache is not None:
        field_cache = preloaded_field_cache
        print(f"[INFO] 成功接收训练集多工况数据字典！共计 {len(field_cache)} 个降水工况。")
    if preloaded_val_field_cache is not None:
        eval_field_cache = preloaded_val_field_cache
        print(f"[INFO] 成功接收独立验证集数据字典！共计 {len(eval_field_cache)} 个降水工况。")
    # ----------------------------------------------------
    epochs = int(epochs)
    n_pde = int(n_pde)
    n_bc = int(n_bc)
    n_ic = int(n_ic)
    if epochs <= 0:
        raise ValueError('epochs must be positive.')
    if ckpt_dir is not None:
        os.makedirs(ckpt_dir, exist_ok=True)

    phreatic_cache = None  # two-level {v: {day: (x,z)}}
    global PHREATIC_SEEPFACE_CACHE
    PHREATIC_SEEPFACE_CACHE = None
    if use_data_constraint:
        if preloaded_phreatic_cache is not None:
            phreatic_cache = preloaded_phreatic_cache
            # Safety guard: even for preloaded cache, only keep the requested training Vs.
            if phreatic_restrict_vs is not None:
                try:
                    _restrict_vs = [float(v) for v in phreatic_restrict_vs]
                    phreatic_cache = {
                        float(k): v for k, v in phreatic_cache.items()
                        if any(abs(float(k) - rv) <= 1e-6 for rv in _restrict_vs)
                    }
                except Exception:
                    pass
            try:
                vlist = sorted([float(k) for k in phreatic_cache.keys()])
            except Exception:
                vlist = []
            # Cap phreatic days per v (ignore extra days beyond drawdown end)
            try:
                for _vv in list(phreatic_cache.keys()):
                    _tcap = int(math.floor(float(_DELTAH) / max(1e-12, abs(float(_vv)))))
                    if phreatic_cache.get(_vv):
                        phreatic_cache[_vv] = {int(d): phreatic_cache[_vv][int(d)] for d in phreatic_cache[_vv].keys()
                                               if int(d) <= _tcap}
            except Exception:
                pass
            print(f'[INFO] Use preloaded phreatic_cache. Vs={vlist} (V={len(vlist)})')
        elif phreatic_root_dir is not None:
            try:
                phreatic_cache = build_phreatic_cache_multi_from_folder(phreatic_root_dir,
                                                                        restrict_vs=phreatic_restrict_vs, verbose=True)
                # Cap phreatic days to the configured drawdown end time (ignore extra files; no manual cleanup needed)
                try:
                    for _vv in list(phreatic_cache.keys()):
                        _tcap = int(math.floor(float(_DELTAH) / max(1e-12, abs(float(_vv)))))
                        if phreatic_cache.get(_vv):
                            phreatic_cache[_vv] = {int(d): phreatic_cache[_vv][int(d)] for d in
                                                   phreatic_cache[_vv].keys() if int(d) <= _tcap}
                except Exception:
                    pass
                if phreatic_cache is None or len(phreatic_cache) == 0:
                    raise ValueError('empty phreatic cache')
            except Exception as e:
                print(f'[WARN] Failed to build multi phreatic cache from folder: {e}. Disable data constraint.')
                use_data_constraint = False
                phreatic_cache = None
                PHREATIC_SEEPFACE_CACHE = None
        elif phreatic_csv_path is not None:
            try:
                tmp_cache, PHREATIC_SEEPFACE_CACHE = build_phreatic_cache_from_csv(phreatic_csv_path,
                                                                                   return_seepage_face=True,
                                                                                   drop_left_vertical_segment=True)
                if phreatic_single_v is None:
                    raise ValueError('phreatic_single_v is required for single-file phreatic constraint')
                phreatic_cache = {float(phreatic_single_v): tmp_cache}
                print(f'[INFO] Phreatic single-file cache built: v={float(phreatic_single_v)} days={len(tmp_cache)}')
            except Exception as e:
                print(f'[WARN] Failed to build phreatic cache: {e}. Disable data constraint.')
                use_data_constraint = False
                phreatic_cache = None
                PHREATIC_SEEPFACE_CACHE = None
    if (field_cache is None) and use_field_constraint and (field_xlsx_path is not None or field_csv_path is not None):
        try:
            if field_xlsx_path is not None:
                field_cache = build_field_cache_from_excels(field_xlsx_path, sheet_name=field_xlsx_sheet,
                                                            filename_day_regex=str(field_excel_day_regex),
                                                            value_is_total_head=bool(field_value_is_total_head),
                                                            value_is_kpa=bool(field_value_is_kpa),
                                                            validate_total_head=True)
            else:
                field_cache = build_field_cache_from_csv(field_csv_path,
                                                         value_is_total_head=bool(field_value_is_total_head),
                                                         value_is_kpa=bool(field_value_is_kpa))
            if field_cache is None or len(field_cache) == 0:
                print('[WARN] Field cache empty. Disable field constraint.')
                use_field_constraint = False
                field_cache = None
            else:
                days_sorted = sorted(field_cache.keys())
                print(
                    f'[INFO] Field cache built: {len(field_cache)} day(s). days=[{days_sorted[0]}..{days_sorted[-1]}]')
        except Exception as e:
            print(f'[WARN] Failed to build field cache: {e}. Disable field constraint.')
            use_field_constraint = False
            field_cache = None
    model = PINN_SpaceTime(width=128, depth=6, t0=0.0, t1=float(T_MAX), g_mode='exp', g_tau=2.0,
                           zero_init_last=True).to(device)
    model.train()
    ic_v_values = []
    try:
        if field_cache is not None and len(field_cache) > 0:
            ic_v_values = sorted([float(k) for k in field_cache.keys()])
        elif phreatic_cache is not None and len(phreatic_cache) > 0:
            ic_v_values = sorted([float(k) for k in phreatic_cache.keys()])
    except Exception:
        ic_v_values = []
    opt = Adam(model.parameters(), lr=float(lr))
    lr0 = float(lr)
    if lr_stage1_epoch is None:
        lr_stage1_epoch = int(t_cap_ramp_epochs)
    if lr_stage2_epoch is None:
        lr_stage2_epoch = int(2 * int(t_cap_ramp_epochs))
    if lr_stage1 is None:
        lr_stage1 = lr0 / 3.0
    if lr_stage2 is None:
        lr_stage2 = lr0 / 6.0
    if rar_freeze_epoch is None:
        rar_freeze_epoch = int(lr_stage2_epoch)

    def _set_lr(new_lr: float):
        new_lr = float(new_lr)
        for pg in opt.param_groups:
            pg['lr'] = new_lr

    rar_buf = RARBufferDay(max_size=30000) if use_rar else None
    relobralo = ReLoBRaLo(7, alpha=float(relobralo_alpha), rho_prob=float(relobralo_rho), tau=float(relobralo_tau),
                          eps=float(relobralo_eps), lam_min=0.2, lam_max=5.0, device=device,
                          dtype=torch.float32) if bool(use_relobralo) else None



    def _default_val_days():
        ds = []
        if val_days is not None:
            return [int(d) for d in val_days]
        if val_mode.lower().strip() == 'field' and eval_field_cache is not None:
            is_multi_v = (len(eval_field_cache) > 0 and isinstance(next(iter(eval_field_cache.values())), dict))
            if is_multi_v:
                day_sets = [set(vc.keys()) for vc in eval_field_cache.values() if isinstance(vc, dict)]
                inter = set.intersection(*day_sets) if len(day_sets) > 0 else set()
                ds = sorted([d for d in inter if 0 <= int(d) <= int(math.floor(float(T_MAX)))])
                if len(ds) == 0:
                    v0 = next(iter(eval_field_cache.keys()))
                    ds = sorted([d for d in eval_field_cache[v0].keys() if 0 <= int(d) <= int(math.floor(float(T_MAX)))])
            else:
                ds = sorted([d for d in eval_field_cache.keys() if 0 <= int(d) <= int(math.floor(float(T_MAX)))])
        elif val_mode.lower().strip() == 'phreatic' and phreatic_cache is not None:
            ds = sorted([d for d in phreatic_cache.keys() if 0 <= int(d) <= int(math.floor(float(T_MAX)))])
        else:
            ds = [0, int(round(float(T_MAX)))]
        if len(ds) == 0:
            ds = [0, int(round(float(T_MAX)))]
        if len(ds) > 6:
            mid = ds[len(ds) // 2]
            ds = [ds[0], mid, ds[-1]]
        return ds

    def _relative_eval_days_for_v(v_key, v_cache):
        if v_cache is None or len(v_cache) == 0:
            return []
        avail = sorted([int(d) for d in v_cache.keys() if 0 <= int(d) <= int(math.floor(float(T_MAX)))])
        if len(avail) == 0:
            return []
        if val_progress_fracs is None or val_days is not None:
            return [int(d) for d in val_days_use if int(d) in set(avail)]
        try:
            v_abs = abs(float(v_key))
        except Exception:
            v_abs = abs(float(V_MIN))
        t_end = min(float(T_MAX), float(DRAWDOWN_DH) / max(v_abs, 1e-12))
        targets = []
        for frac in val_progress_fracs:
            f = float(np.clip(frac, 0.0, 1.0))
            tgt = int(round(f * t_end))
            targets.append(max(0, int(tgt)))
        picked = []
        for tgt in targets:
            best_d = min(avail, key=lambda dd: (abs(int(dd) - int(tgt)), int(dd)))
            picked.append(int(best_d))
        out = []
        seen = set()
        for d in picked:
            if d not in seen:
                out.append(int(d))
                seen.add(int(d))
        return out

    def _val_days_desc():
        if val_mode.lower().strip() == 'field' and val_days is None and val_progress_fracs is not None:
            fr = [float(f) for f in val_progress_fracs]
            return f'relative_fracs={fr}'
        return f'days={val_days_use}'

    val_days_use = _default_val_days()
    print(f'[INFO] Validation mode={val_mode}, {_val_days_desc()}')
    if val_mode.lower().strip() == 'field' and eval_field_cache is not None and val_days is None and val_progress_fracs is not None:
        is_multi_v = (len(eval_field_cache) > 0 and isinstance(next(iter(eval_field_cache.values())), dict))
        if is_multi_v:
            day_map = {f'v={float(v_key):g}': _relative_eval_days_for_v(v_key, v_cache) for v_key, v_cache in eval_field_cache.items()}
            print(f'[INFO] Relative-progress validation days by scenario: {day_map}')

    if t_cap_start is None:
        t_cap_start = min(1.0, float(T_MAX))
    t_cap_start = float(max(0.0, min(float(T_MAX), float(t_cap_start))))
    t_cap_ramp_epochs = int(max(1, t_cap_ramp_epochs))

    def time_curriculum(ep_: int):
        p = float(np.clip(ep_ / (t_cap_ramp_epochs + 1e-12), 0.0, 1.0))
        t_cap = t_cap_start + p * (float(T_MAX) - t_cap_start)
        end_ratio = float(end_ratio_final) * p
        bias_p = float(bias_power_start + (1.0 - bias_power_start) * p)
        w_power = float(end_weight_power_final) * p
        return (float(t_cap), float(end_ratio), float(bias_p), float(w_power))

    def _ramp(ep_, ramp_epochs):
        if ramp_epochs is None or int(ramp_epochs) <= 0:
            return 1.0
        return float(np.clip(ep_ / (float(ramp_epochs) + 1e-12), 0.0, 1.0))

    def pde_fac(ep_):
        s = _ramp(ep_, pde_ramp_epochs)
        return pde_min_fac + (1.0 - pde_min_fac) * s

    def seep_fac(ep_):
        minf = float(np.clip(seep_min_fac, 0.0, 1.0))
        if seep_ramp_epochs is None or int(seep_ramp_epochs) <= 0:
            return 1.0
        start = int(max(0, seep_delay_epochs))
        if ep_ <= start:
            return minf
        s = float(np.clip((ep_ - start) / (float(seep_ramp_epochs) + 1e-12), 0.0, 1.0))
        return minf + (1.0 - minf) * s

    def data_fac(ep_):
        minf = float(np.clip(data_min_fac, 0.0, 1.0))
        start = int(max(0, data_delay_epochs))
        ramp = int(max(0, data_ramp_epochs))
        if ep_ <= start:
            return minf
        if ramp <= 0:
            return 1.0
        s = float(np.clip((ep_ - start) / (float(ramp) + 1e-12), 0.0, 1.0))
        return minf + (1.0 - minf) * s

    best_score = float('inf')
    best_state = None
    best_epoch = -1
    best_metrics = None
    best_path = os.path.join(ckpt_dir, 'best_route1.pt') if ckpt_dir is not None else None

    @torch.no_grad()
    def evaluate(ep_):
        nonlocal best_score, best_state, best_epoch, best_metrics
        mode = val_mode.lower().strip()
        if mode == 'field' and eval_field_cache is not None:
            maes = []
            details = {}
            is_multi_v = (len(eval_field_cache) > 0 and isinstance(next(iter(eval_field_cache.values())), dict))
            if is_multi_v:
                v_scores = []
                day_spec = {}
                for v_key, v_cache in eval_field_cache.items():
                    days_this_v = _relative_eval_days_for_v(v_key, v_cache)
                    day_spec[f'v={float(v_key):g}'] = [int(d) for d in days_this_v]
                    maes_v = []
                    for d in days_this_v:
                        dd = int(d)
                        if dd not in v_cache:
                            continue
                        m = eval_field_against_cache(model, v_cache, day_index=dd, v_val=float(v_key), t_eval=float(dd),
                                                     batch_size=16384)
                        if m is None:
                            continue
                        maes_v.append(float(m['mae']))
                        maes.append(float(m['mae']))
                        details[f'v={float(v_key):g}|day={dd}'] = m
                    if len(maes_v) > 0:
                        v_scores.append(float(np.mean(maes_v)))
                if len(maes) == 0:
                    return None
                score = float(np.mean(v_scores)) if (bool(val_equal_weight_by_v) and len(v_scores) > 0) else float(np.mean(maes))
                metrics = {'score': score, 'mode': 'field', 'days': day_spec, 'details': details,
                           'val_equal_weight_by_v': bool(val_equal_weight_by_v)}
            else:
                v_single = float(V_MIN)
                days_this_v = _relative_eval_days_for_v(v_single, eval_field_cache)
                for d in days_this_v:
                    dd = int(d)
                    m = eval_field_against_cache(model, eval_field_cache, day_index=dd, v_val=v_single, t_eval=float(dd),
                                                 batch_size=16384)
                    if m is None:
                        continue
                    maes.append(float(m['mae']))
                    details[int(dd)] = m
                if len(maes) == 0:
                    return None
                score = float(np.mean(maes))
                metrics = {'score': score, 'mode': 'field', 'days': days_this_v, 'details': details}
        elif mode == 'phreatic' and phreatic_cache is not None:
            maes = []
            details = {}
            for d in val_days_use:
                m = eval_phreatic_against_cache(model, day_index=int(d), t_eval=float(d), device_unused=None,
                                                ph_cache=phreatic_cache, v_val=float(V_MIN), n_x=201, n_z=401,
                                                method='scan', front_x_max=front_x_max)
                if m is None:
                    continue
                maes.append(float(m['mae']))
                details[int(d)] = m
            if len(maes) == 0:
                return None
            score = float(np.mean(maes))
            metrics = {'score': score, 'mode': 'phreatic', 'days': val_days_use, 'details': details}
        else:
            return None
        try:
            with torch.enable_grad():
                n_mb = 2048
                x_mb, z_mb, t_mb, v_mb = sample_interior_day_parametric(
                    n_mb, 0.0, float(T_MAX), focus_line=None, end_ratio=0.0,
                    bias_power=1.0, v=None, require_grad_v=True)
                mb = eval_mass_balance_proxy(model, x_mb, z_mb, t_mb, v_mb)
                if 'multi_v_paths' in globals() and len(multi_v_paths) > 0:
                    probe_v = sorted(list(multi_v_paths.keys()))[len(multi_v_paths) // 2]
                else:
                    probe_v = 0.5 * (float(V_MIN) + float(V_MAX))
                probe_v_t = torch.tensor([[float(probe_v)]], device=device, dtype=torch.float32)
                probe_t = min(15.0, float(Tend_of_v(probe_v_t).detach().cpu().item()))
                mbi = transient_mass_balance_integral(
                    model, t_val=float(probe_t), v_val=float(probe_v), n_int=1024, n_bnd=256)
            metrics['mb_mean'] = mb['mb_mean']
            metrics['mb_p95'] = mb['mb_p95']
            metrics['MBint'] = mbi['MB_int']
            metrics['Sdot'] = mbi['Sdot']
            metrics['Qleft'] = mbi['Qleft']
            metrics['Qright'] = mbi['Qright']
            metrics['Qtop'] = mbi['Qtop']
            metrics['Qbed'] = mbi['Qbed']
        except Exception:
            metrics['mb_mean'] = float('nan')
            metrics['mb_p95'] = float('nan')
            metrics['MBint'] = float('nan')
            metrics['Sdot'] = float('nan')
            metrics['Qleft'] = float('nan')
            metrics['Qright'] = float('nan')
            metrics['Qtop'] = float('nan')
            metrics['Qbed'] = float('nan')
        t_cap_eval, _, _, _ = time_curriculum(int(ep_))
        allow_best_update = (float(t_cap_eval) >= float(T_MAX) * float(BEST_UPDATE_MIN_TCAP_FRAC))
        if allow_best_update and (score + 1e-12 < best_score):
            best_score = float(score)
            best_epoch = int(ep_)
            best_metrics = metrics
            best_state = copy.deepcopy(model.state_dict())
            if best_path is not None:
                torch.save({'epoch': best_epoch, 'score': best_score, 'model_state': best_state, 'metrics': best_metrics}, best_path)
            print(f"[BEST] Ep{ep_:6d} score={best_score:.4e} mode={metrics['mode']} saved={best_path} | MBmean={metrics.get('mb_mean', float('nan')):.3e} MBp95={metrics.get('mb_p95', float('nan')):.3e} MBint={metrics.get('MBint', float('nan')):.3e}")
        else:
            tag = '[EVAL]' if allow_best_update else '[EVAL-HOLD]'
            print(f"{tag} Ep{ep_:6d} score={float(score):.4e} (best={best_score:.4e} @Ep{best_epoch}) t_cap={float(t_cap_eval):.2f} | MBmean={metrics.get('mb_mean', float('nan')):.3e} MBp95={metrics.get('mb_p95', float('nan')):.3e} MBint={metrics.get('MBint', float('nan')):.3e}")
        return metrics

    # ---- A/C) Training-phase state ----
    full_time_epoch = None  # first epoch when t_cap reaches T_MAX (or very close)
    seep_dir_start_epoch = None  # first epoch when t_cap reaches SEEPFACE_DIR_START_TCAP_FRAC*T_MAX
    BEST_UPDATE_MIN_TCAP_FRAC = 0.98  # only update BEST when t_cap >= frac*T_MAX
    SEEPFACE_DIR_RAMP_EPOCHS = 2000  # C) ramp seepage-face Dirichlet weight after full-time is reached

    for ep in range(1, epochs + 1):
        opt.zero_grad(set_to_none=True)
        t_cap, end_ratio, bias_p, w_power = time_curriculum(ep)
        # ---- B) Day sampling cap follows current t_cap (avoid using future-day data) ----
        if full_time_epoch is None and float(t_cap) >= float(T_MAX) - 1e-6:
            full_time_epoch = int(ep)

        if seep_dir_start_epoch is None and float(t_cap) >= float(SEEPFACE_DIR_START_TCAP_FRAC) * float(T_MAX) - 1e-6:
            seep_dir_start_epoch = int(ep)
        day_cap = int(min(float(T_MAX), math.floor(float(t_cap)) + 1))
        if ep <= int(lr_stage1_epoch):
            lr_now = lr0
        elif ep <= int(lr_stage2_epoch):
            lr_now = float(lr_stage1)
        else:
            lr_now = float(lr_stage2)
        if abs(float(opt.param_groups[0].get('lr', lr0)) - float(lr_now)) > 1e-15:
            _set_lr(lr_now)
        if use_rar and rar_buf is not None and (ep > int(rar_warmup_epochs)):
            s = float(np.clip((ep - int(rar_warmup_epochs)) / (epochs - int(rar_warmup_epochs) + 1e-12), 0.0, 1.0))
            rar_ratio = float(rar_ratio_max) * s
        else:
            rar_ratio = 0.0
        t0 = 0.0
        t1 = float(t_cap)
        lpde, lpde_raw = loss_pde_day(model, n_pde, t0, t1, focus_line=None, rar_buffer=rar_buf, rar_ratio=rar_ratio,
                            end_ratio=end_ratio, bias_power=bias_p, w_power=w_power)
        lsub = loss_left_submerged_dirichlet(model, n_bc, t0, t1, end_ratio=end_ratio, bias_power=bias_p,
                                             w_power=w_power)
        lseep = loss_left_seepage_face(model, n_bc, t0, t1, end_ratio=end_ratio, bias_power=bias_p, w_power=w_power)
        lbed = loss_bed_noflow_flux(
            model, n_bc, t0, t1, end_ratio=end_ratio, bias_power=bias_p, w_power=w_power,
            hotspot_ratio=float(bed_hotspot_ratio), hotspot_xmin=float(bed_hotspot_xmin),
            hotspot_xmax=float(bed_hotspot_xmax), fast_v_power=float(bed_fast_v_power),
            topk_frac=float(bed_out_topk_frac), topk_w=float(bed_out_topk_w),
            int_w=float(bed_out_int_w), hot_w=float(bed_out_hot_w),
            stab_w=float(bed_out_stab_w), anchor_ratio=float(bed_anchor_ratio)
        )
        ltop = loss_top_noflow_flux(model, n_bc, t0, t1, end_ratio=end_ratio, bias_power=bias_p, w_power=w_power)
        lwl = 0.0
        lwl_band = 0.0
        if float(w_wl) > 0.0:
            t_wl = sample_t_day(int(n_wl), float(t0), float(t1), end_ratio=float(end_ratio), bias_power=float(bias_p))
            nwl = int(n_wl)
            x_max = float(wl_x_max)
            if x_max <= 0.0:
                x_wl = torch.zeros((nwl, 1), device=device)
                wx = torch.ones_like(x_wl)
            else:
                x_wl = torch.rand((nwl, 1), device=device) ** 2 * x_max
                xd = float(wl_x_decay)
                wx = torch.exp(-x_wl / (xd + 1e-12)) if xd > 0.0 else torch.ones_like(x_wl)
            v_wl = float(V_MIN) + torch.rand_like(t_wl) * (float(V_MAX) - float(V_MIN))
            z_wl = Hres_of_t_v(t_wl, v_wl)
            psi_wl = model(x_wl, z_wl, t_wl, v_wl)
            lwl = torch.sum(wx * psi_wl ** 2) / (torch.sum(wx) + 1e-12)
        if float(w_wl_band) > 0.0 and float(wl_z_band) > 0.0:
            nb = int(n_wl_band)
            t_b = sample_t_day(nb, float(t0), float(t1), end_ratio=float(end_ratio), bias_power=float(bias_p))
            x_max = float(wl_x_max)
            if x_max <= 0.0:
                x_b = torch.zeros((nb, 1), device=device)
                wxb = torch.ones_like(x_b)
            else:
                x_b = torch.rand((nb, 1), device=device) ** 2 * x_max
                xd = float(wl_x_decay)
                wxb = torch.exp(-x_b / (xd + 1e-12)) if xd > 0.0 else torch.ones_like(x_b)
            band = float(wl_z_band)
            s = (torch.rand((nb, 1), device=device) * 2.0 - 1.0) * band
            v_b = float(V_MIN) + torch.rand_like(t_b) * (float(V_MAX) - float(V_MIN))
            H_b = Hres_of_t_v(t_b, v_b)
            z_b = H_b + s
            zb_dom = z_bed(x_b)
            zt_dom = z_top(x_b)
            z_b = torch.max(torch.min(z_b, zt_dom), zb_dom)
            psi_b = model(x_b, z_b, t_b, v_b)
            psi_dir = H_b - z_b
            eps = float(wl_eps)
            if eps <= 0.0:
                w_sub = (s <= 0.0).float()
            else:
                w_sub = torch.sigmoid(-s / eps)
            w_above = 1.0 - w_sub
            term = w_sub * (psi_b - psi_dir) ** 2 + w_above * torch.relu(psi_b) ** 2
            lwl_band = torch.sum(wxb * term) / (torch.sum(wxb) + 1e-12)
            ramp = int(wl_band_ramp_epochs)
            if ramp > 0:
                fac = float(min(1.0, ep / float(ramp)))
                lwl_band = lwl_band * fac
        lmono = 0.0
        if float(w_mono) > 0.0:
            lmono = loss_monotone_dpsidz(model, int(mono_n), t0, t1, focus_line=None, end_ratio=end_ratio,
                                         bias_power=bias_p)
        chosen_phreatic_days = None
        ldata = 0.0
        chosen_phreatic_pairs = None  # list[(v, day)]
        if use_data_constraint and phreatic_cache is not None and (float(w_data) > 0.0):
            v_keys = list(phreatic_cache.keys())
            if len(v_keys) > 0:
                nv = int(max(1, phreatic_vs_per_epoch))
                nv = min(nv, len(v_keys))
                chosen_vs = list(np.random.choice(v_keys, size=nv, replace=False))
                acc = []
                pairs = []
                for vv in chosen_vs:
                    day_keys = sorted(phreatic_cache[vv].keys())
                    # B) only use days within current curriculum window
                    day_keys = [int(dd) for dd in day_keys if int(dd) <= int(day_cap)]
                    if len(day_keys) == 0:
                        continue
                    kd = int(max(1, phreatic_days_per_v))
                    chosen_days = list(np.random.choice(day_keys, size=kd, replace=True))
                    for d in chosen_days:
                        pairs.append((float(vv), int(d)))
                        li = loss_data_phreatic_fixed_t(model, phreatic_cache[vv], day=int(d), n=int(n_data),
                                                        v_val=float(vv), left_x_max=phreatic_left_x_max,
                                                        left_ratio=phreatic_left_ratio,
                                                        force_front_k=int(phreatic_force_front_k))
                        if li is not None:
                            acc.append(li)
                chosen_phreatic_pairs = pairs
                if len(acc) > 0:
                    ldata = torch.mean(torch.stack(acc))
        lseep_dir = 0.0
        # ---- C) Seepage-face Dirichlet segment weight: start at 0, ramp after full-time is reached ----
        w_seepface_dir_eff = 0.0
        if phreatic_cache is not None and float(w_seepface_dir) > 0.0 and (seep_dir_start_epoch is not None):
            sdir = float(
                np.clip((ep - int(seep_dir_start_epoch)) / (float(SEEPFACE_DIR_RAMP_EPOCHS) + 1e-12), 0.0, 1.0))
            w_seepface_dir_eff = float(w_seepface_dir) * sdir
        if phreatic_cache is not None and float(w_seepface_dir_eff) > 0.0:
            acc = []
            pairs = chosen_phreatic_pairs
            if pairs is None or len(pairs) == 0:
                v_keys = list(phreatic_cache.keys())
                if len(v_keys) > 0:
                    nv = int(max(1, phreatic_vs_per_epoch))
                    nv = min(nv, len(v_keys))
                    chosen_vs = list(np.random.choice(v_keys, size=nv, replace=False))
                    pairs = []
                    for vv in chosen_vs:
                        day_keys = sorted(phreatic_cache[vv].keys())
                        # B) only use days within current curriculum window
                        day_keys = [int(dd) for dd in day_keys if int(dd) <= int(day_cap)]
                        if len(day_keys) == 0:
                            continue
                        kd = int(max(1, phreatic_days_per_v))
                        chosen_days = list(np.random.choice(day_keys, size=kd, replace=True))
                        for d in chosen_days:
                            pairs.append((float(vv), int(d)))
            if pairs is not None and len(pairs) > 0:
                for vv, d in pairs:
                    li = loss_left_seepageface_dirichlet_segment_fixed_t(model, phreatic_cache[float(vv)], day=int(d),
                                                                         v_val=float(vv), n=int(n_seepface_dir),
                                                                         tol_x=1e-3, qn_tol=float(seepface_qn_tol),
                                                                         add_no_flow_above=bool(
                                                                             seepface_add_no_flow_above),
                                                                         n_above=int(seepface_n_above))
                    if li is not None:
                        acc.append(li)
            if len(acc) > 0:
                lseep_dir = torch.mean(torch.stack(acc))
        lfield = 0.0
        # 【修改】现在的 field_cache 是一个两层字典: {v_val: {day: data}}
        if use_field_constraint and field_cache is not None and (float(w_field) > 0.0):
            v_keys = list(field_cache.keys())
            if len(v_keys) > 0:
                acc = []
                # 每次 epoch 随机挑几个工况来训练（field_vs_per_epoch<=0 表示全挑）
                chosen_vs = list(v_keys)
                np.random.shuffle(chosen_vs)
                k_vs = int(field_vs_per_epoch) if field_vs_per_epoch is not None else 0
                if k_vs > 0:
                    k_vs = min(k_vs, len(chosen_vs))
                    chosen_vs = chosen_vs[:k_vs]

                for v_val in chosen_vs:
                    v_cache = field_cache[v_val]
                    days = sorted(v_cache.keys())
                    # B) only use days within current curriculum window
                    days = [int(dd) for dd in days if int(dd) <= int(day_cap)]
                    if len(days) > 0:
                        k = int(max(1, field_days_per_epoch))
                        chosen_days = list(np.random.choice(days, size=k, replace=True))
                        for d in chosen_days:
                            # 注意：传入了 v_val
                            li = loss_data_field_fixed_t(model, v_cache, day=int(d), v_val=float(v_val), n=int(n_field),
                                                         huber_delta=float(field_huber_delta),
                                                         psi_band=float(field_psi_band),
                                                         front_ratio=float(field_front_ratio),
                                                         sat_ratio=float(field_sat_ratio), left_x_max=field_left_x_max,
                                                         left_front_ratio=float(field_left_front_ratio),
                                                         left_strip_ratio=float(field_left_strip_ratio))
                            if li is not None:
                                acc.append(li)
                if len(acc) > 0:
                    lfield = torch.mean(torch.stack(acc))
        # v-direction smoothness regularizer (helps generalization to unseen v like -2.5)
        lvs = torch.tensor(0.0, device=device)
        if (float(w_vsmooth) > 0.0) and (int(n_vsmooth) > 0) and (ep >= int(vsmooth_start_epoch)):
            lvs = loss_v_smooth_day(model, int(n_vsmooth), t0, t1, mode=str(vsmooth_mode), end_ratio=end_ratio,
                                    bias_power=bias_p)

        fac_pde = float(pde_fac(ep))
        fac_seep = float(seep_fac(ep))
        fac_data = float(data_fac(ep))
        lic = loss_ic_soft(
            model,
            n=n_ic,
            v_values=ic_v_values if len(ic_v_values) > 0 else None,
            x_bias_ratio=float(BIAS_RATIO)
        )

        # ------------------ Assemble loss (ReLoBRaLo / fixed weights) ------------------
        L_ic = float(w_ic) * lic
        L_pde = float(w_pde) * fac_pde * lpde
        L_bc = float(w_leftD) * lsub + float(w_bed) * lbed + float(w_top) * ltop
        L_seep = fac_seep * (float(w_seep) * lseep + float(w_seepface_dir_eff) * lseep_dir)
        L_data = fac_data * (float(w_data) * ldata + float(w_field) * lfield)
        L_wl = float(w_wl) * lwl + float(w_wl_band) * lwl_band
        L_mono = float(w_mono) * lmono
        groups = [L_ic, L_pde, L_bc, L_seep, L_data, L_wl, L_mono]
        lam = None
        if relobralo is not None:
            g = torch.stack(
                [(v if isinstance(v, torch.Tensor) else torch.tensor(float(v), device=device)) for v in groups])
            lam = relobralo.weights(g.detach())
            if int(relobralo_warmup) > 0 and ep <= int(relobralo_warmup):
                lam = torch.ones_like(lam)
            loss = torch.sum(lam * g)
        else:
            loss = sum(groups)
        loss = loss + float(w_vsmooth) * lvs
        loss.backward()
        opt.step()
        if use_rar and rar_buf is not None and (ep % int(rar_update_every) == 0) and (ep > int(rar_warmup_epochs)):
            if rar_freeze_epoch is None or ep < int(rar_freeze_epoch):
                update_rar_buffer_day(model, t0, t1, rar_buf, focus_line=None, candidates=int(rar_candidates),
                                      add=int(rar_add))
        if ep == 1 or ep % 50 == 0:
            with torch.no_grad():
                errR = monitor_right_bc_mean_abs(model, n=512, t_eval=float(min(t1, float(T_MAX))))
            print(
                f"Ep{ep:6d}/{epochs} t_cap={t1:.3f} end_ratio={end_ratio:.2f} bias_p={bias_p:.2f} fac(pde)={pde_fac(ep):.2f} fac(seep)={seep_fac(ep):.2f} fac(data)={data_fac(ep):.2f} lr={float(opt.param_groups[0].get('lr', lr0)):.1e} Loss={float(loss.detach().item()):.3e} IC={float(lic.detach().item()):.3e} PDE={float(lpde.detach().item()):.3e} PDEraw={float(lpde_raw.detach().item()):.3e} Lsub={float(lsub.detach().item()):.3e} Lseep={float(lseep.detach().item()):.3e} SFdir={(float(lseep_dir.detach().item()) if isinstance(lseep_dir, torch.Tensor) else float(lseep_dir)):.3e} Bed={float(lbed.detach().item()):.3e} Top={float(ltop.detach().item()):.3e} WL={(float(lwl.detach().item()) if isinstance(lwl, torch.Tensor) else float(lwl)):.3e} WLB={(float(lwl_band.detach().item()) if isinstance(lwl_band, torch.Tensor) else float(lwl_band)):.3e} Data={(float(ldata.detach().item()) if isinstance(ldata, torch.Tensor) else float(ldata)):.3e} Field={(float(lfield.detach().item()) if isinstance(lfield, torch.Tensor) else float(lfield)):.3e} Vsmooth={(float(lvs.detach().item()) if isinstance(lvs, torch.Tensor) else float(lvs)):.3e} |errR|={errR:.2e} RARbuf={(len(rar_buf) if rar_buf is not None else 0)}{(' RLB=' + str([float(x) for x in lam.detach().cpu().tolist()])) if (lam is not None and (int(relobralo_print_every) <= 0 or ep % int(relobralo_print_every) == 0)) else ''}")
        if best_eval_every is not None and int(best_eval_every) > 0 and (ep % int(best_eval_every) == 0):
            evaluate(ep)
    if best_state is not None:
        model.load_state_dict(best_state)
        model.eval()
        print(f'[INFO] Restored best checkpoint: score={best_score:.4e} @Ep{best_epoch}')

    return (model, (phreatic_cache, field_cache))


if __name__ == '__main__':
    # ===================== 预测工况（训练集中没有） =====================
    # 例如：-2.5 m/d 不在训练集中，这才是“真正的预测/泛化”。
    # V_PRED 变量已移除：批量预测模式会自动扫描预测工况文件夹

    # ===================== 训练集工况（有数据） =====================
    # 方式A（小数据量）：手动列出训练工况：键为下降速率 v (m/d)，值为该速率下每天 Excel 的文件夹路径
    manual_multi_v_paths = {
        -5.0: str(_PAPER_ROOT / 'GeoStudio/fields/drawdown/瞬态渗流场/训练及验证数据/压力水头数据/库水位下降5.0md'),
        -3.0: str(_PAPER_ROOT / 'GeoStudio/fields/drawdown/瞬态渗流场/训练及验证数据/压力水头数据/库水位下降3.0md'),
        -1.0: str(_PAPER_ROOT / 'GeoStudio/fields/drawdown/瞬态渗流场/训练及验证数据/压力水头数据/库水位下降1.0md'),
    }

    # 方式B（推荐用于 2.0~5.0、0.1 步长的大批量工况）：自动扫描训练根目录下的子文件夹
    # 你只需要把工况文件夹按类似“库水位下降2.1md/Day*.xlsx”放到 TRAIN_CASES_ROOT 下即可自动加入训练。
    AUTO_SCAN_TRAIN_CASES = True
    TRAIN_CASES_ROOT = str(_PAPER_ROOT / 'GeoStudio/fields/drawdown/瞬态渗流场/训练及验证数据/压力水头数据')
    TRAIN_CASE_DIR_REGEX =  r"库水位下降\s*([0-9]+(?:\.[0-9]+)?)\s*md"
    TRAIN_INCLUDE_VS = None  # 自动扫描全部工况，再按 EXPLICIT_TRAIN_VS / EXPLICIT_VAL_VS 显式划分
    TRAIN_EXCLUDE_VS = []  # 如有需要，在此列表中排除特定工况以防数据泄漏（如 [-3.3]）

    multi_v_paths = manual_multi_v_paths
    if bool(AUTO_SCAN_TRAIN_CASES):
        auto_paths = auto_build_multi_v_paths(TRAIN_CASES_ROOT, TRAIN_CASE_DIR_REGEX, recursive=False,
                                              v_min=float(V_MIN), v_max=float(V_MAX),
                                              include_vs=TRAIN_INCLUDE_VS, exclude_vs=TRAIN_EXCLUDE_VS)
        if len(auto_paths) > 0:
            multi_v_paths = auto_paths
            print(f"[INFO] Auto-scanned training cases: V={len(multi_v_paths)} Vs={sorted(list(multi_v_paths.keys()))}")
        else:
            print("[WARN] Auto-scan found 0 training cases, fall back to manual_multi_v_paths.")

    # 注意：预测工况不应混入训练集（在 TRAIN_EXCLUDE_VS 中排除）

    # ===================== (可选) 训练阶段：浸润线数据约束（多工况，从一个文件夹读取） =====================
    USE_PHREATIC_CONSTRAINT = True  # 开启浸润线数据约束，改善渗流面区域精度
    PHREATIC_ROOT_DIR = str(_PAPER_ROOT / 'GeoStudio/fields/drawdown/瞬态渗流场/训练及验证数据/浸润线数据')

    # ===================== 监督数据划分配置（按工况 v 显式划分，避免同工况泄漏） =====================
    EXPLICIT_TRAIN_VS = [-1.0, -2.0, -3.0]  # 训练集：1.0/2.0/3.0 m/d
    EXPLICIT_VAL_VS = [-1.5, -2.5]  # 验证集：1.5/2.5 m/d
    all_vs_found = sorted([float(v) for v in multi_v_paths.keys()])
    train_vs = [float(v) for v in EXPLICIT_TRAIN_VS if any(abs(float(vv) - float(v)) <= 1e-6 for vv in all_vs_found)]
    val_vs = [float(v) for v in EXPLICIT_VAL_VS if any(abs(float(vv) - float(v)) <= 1e-6 for vv in all_vs_found)]
    test_vs = [float(v) for v in all_vs_found if float(v) not in set(train_vs).union(set(val_vs))]

    missing_train_vs = [float(v) for v in EXPLICIT_TRAIN_VS if float(v) not in set(train_vs)]
    missing_val_vs = [float(v) for v in EXPLICIT_VAL_VS if float(v) not in set(val_vs)]
    if len(missing_train_vs) > 0:
        raise ValueError(f'Missing required training scenarios: {missing_train_vs}. Found={all_vs_found}')
    if len(missing_val_vs) > 0:
        raise ValueError(f'Missing required validation scenarios: {missing_val_vs}. Found={all_vs_found}')

    train_v_paths = {float(v): multi_v_paths[float(v)] for v in sorted(train_vs)}
    val_v_paths = {float(v): multi_v_paths[float(v)] for v in sorted(val_vs)}
    test_v_paths = {float(v): multi_v_paths[float(v)] for v in sorted(test_vs)}
    print(f"[INFO] Train Vs={sorted(train_v_paths.keys())}")
    print(f"[INFO] Val   Vs={sorted(val_v_paths.keys())}")
    print(f"[INFO] Test  Vs={sorted(test_v_paths.keys())}")
    PHREATIC_TRAIN_VS = sorted([float(v) for v in train_v_paths.keys()])  # 只允许训练工况进入浸润线约束

    # ===================== Full-field settings =====================
    FIELD_X_TARGETS = (1.0, 3.0, 5.0, 8.0, 12.0, 16.0, 20.0, 30.0, 40.0, 60.0, 100.0, 200.0, 300.0, 380.0)
    FIELD_X_TOL = 3.0
    FIELD_Z_FRACS = (0.15, 0.35, 0.55, 0.75, 0.9)

    # ===================== 稀疏采样配置 =====================
    # 每个训练工况只取几天（前/中/后），模拟真实工程中有限的监测时间
    SPARSE_DAY_FRACS = (0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95)  # ~12天（含Day0）
    SPARSE_POINTS = True  # 每天只取少量监测点（而非全场数据）

    def _select_sparse_days(cache_v: dict, v_val: float, day_fracs=SPARSE_DAY_FRACS) -> dict:
        """从全量缓存中只保留前/中/后几天，模拟稀疏时间采样"""
        if cache_v is None or len(cache_v) == 0:
            return cache_v
        all_days = sorted(cache_v.keys())
        if len(all_days) <= len(day_fracs):
            return cache_v  # 天数本来就少，全保留
        t_end = max(all_days)
        selected = set()
        for frac in day_fracs:
            target = int(round(frac * t_end))
            # 找最接近的可用天
            best = min(all_days, key=lambda d: abs(d - target))
            selected.add(best)
        # 始终保留 Day0（初始条件）
        if 0 in cache_v:
            selected.add(0)
        out = {d: cache_v[d] for d in sorted(selected) if d in cache_v}
        print(f"    [SPARSE] v={v_val}: {len(all_days)}天 → {len(out)}天, 选中={sorted(out.keys())}")
        return out

    def _build_cache_from_paths(v_paths: dict[float, str], sparse_monitor: bool = False,
                                 sparse_days: bool = False):
        out = {}
        max_day = 0
        for v_val, path in v_paths.items():
            if not os.path.exists(path):
                print(f"[WARN] 找不到路径，跳过此工况: {path}")
                continue
            print(f"========== 正在加载工况 v = {float(v_val)} m/d 的压力水头数据 ==========")
            cache_v = build_field_cache_from_excels(
                path, sheet_name=0, filename_day_regex=r'day\s*([0-9]+)',
                value_is_total_head=False, value_is_kpa=False, validate_total_head=True
            )
            # 1) 截断超出下降时间的天数
            t_end_cap = int(math.floor(float(_DELTAH) / max(1e-12, abs(float(v_val)))))
            if cache_v:
                cache_v = {int(d): cache_v[int(d)] for d in cache_v.keys() if int(d) <= t_end_cap}
            # 2) 稀疏天数选择（只保留前/中/后几天）
            if sparse_days and cache_v:
                cache_v = _select_sparse_days(cache_v, v_val)
            # 3) 稀疏空间点（每天只取少量监测位置）
            if sparse_monitor and cache_v:
                cache_v = sparsify_field_cache_by_xz(
                    cache_v,
                    x_targets=FIELD_X_TARGETS,
                    x_tol=FIELD_X_TOL,
                    z_mode='fraction',
                    z_fracs=FIELD_Z_FRACS,
                )
            out[float(v_val)] = cache_v
            if cache_v:
                max_day = max(max_day, max(cache_v.keys()))
        return out, int(max_day)

    # 训练集：稀疏天数 + 稀疏监测点
    print("\n===== 训练集（稀疏采样）=====")
    preloaded_cache, train_max_day = _build_cache_from_paths(
        train_v_paths, sparse_monitor=SPARSE_POINTS, sparse_days=True)
    # 验证集：保留全量数据（公平评估）
    print("\n===== 验证集（全量数据）=====")
    preloaded_val_cache, val_max_day = _build_cache_from_paths(
        val_v_paths, sparse_monitor=False, sparse_days=False)
    # 测试集
    preloaded_test_cache, test_max_day = _build_cache_from_paths(
        test_v_paths, sparse_monitor=False, sparse_days=False)
    global_max_day = max(int(train_max_day), int(val_max_day), int(test_max_day),
                         int(math.ceil(float(_DELTAH) / max(1e-12, abs(float(V_MAX))))))
    T_MAX = float(global_max_day)
    print(f"\n[INFO] 自动推断全局时间窗口 T_MAX = {T_MAX} 天（train/val/test union）\n")

    # ===================== 预加载浸润线数据（稀疏天数）=====================
    preloaded_phreatic = None
    if USE_PHREATIC_CONSTRAINT and os.path.isdir(PHREATIC_ROOT_DIR):
        print("\n===== 浸润线数据（稀疏采样）=====")
        try:
            _ph_full = build_phreatic_cache_multi_from_folder(
                PHREATIC_ROOT_DIR, restrict_vs=PHREATIC_TRAIN_VS, verbose=True)
            # 对浸润线也做稀疏天数选择（和压力水头一样的策略）
            preloaded_phreatic = {}
            for _vv, _vcache in _ph_full.items():
                if _vcache is None or len(_vcache) == 0:
                    continue
                # 先截断超出下降时间的天数
                _tcap = int(math.floor(float(_DELTAH) / max(1e-12, abs(float(_vv)))))
                _vcache = {int(d): _vcache[int(d)] for d in _vcache.keys() if int(d) <= _tcap}
                # 再稀疏选天
                _vcache = _select_sparse_days(_vcache, _vv)
                if _vcache and len(_vcache) > 0:
                    preloaded_phreatic[float(_vv)] = _vcache
            if len(preloaded_phreatic) == 0:
                print("[WARN] 浸润线稀疏采样后为空，关闭浸润线约束")
                preloaded_phreatic = None
            else:
                total_days = sum(len(vc) for vc in preloaded_phreatic.values())
                print(f"[INFO] 浸润线稀疏采样完成: {len(preloaded_phreatic)}个工况, 共{total_days}天")
        except Exception as e:
            print(f"[WARN] 浸润线加载失败: {e}")
            preloaded_phreatic = None

    OUTPUT_ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', 'standalone_outputs', 'soft_ic'))
    os.makedirs(OUTPUT_ROOT_DIR, exist_ok=True)
    ckpt_dir = os.path.join(OUTPUT_ROOT_DIR, 'checkpoints_soft_ic_drawdown')
    os.makedirs(ckpt_dir, exist_ok=True)

    # ===================== 开始训练（只用训练集数据约束） =====================
    # ===================== 训练 or 直接加载 best checkpoint =====================
    # 如果你已经训练过并且 checkpoints_parametric/best_route1.pt 存在，默认会直接加载并进入预测阶段（避免重复训练）。
    FORCE_TRAIN =   False  # 本次修复了浸润线训练/验证泄漏风险，必须重新训练，不能复用旧checkpoint
    best_path = os.path.join(ckpt_dir, 'best_route1.pt')
    if (not FORCE_TRAIN) and os.path.exists(best_path):
        print(f"[INFO] Found best checkpoint: {best_path}. Skip training and load for prediction.")
        model = PINN_SpaceTime(width=128, depth=6, t0=0.0, t1=float(T_MAX), g_mode='exp', g_tau=2.0,
                               zero_init_last=True).to(device)
        ck = torch.load(best_path, map_location=device)
        state = ck.get('model_state', ck.get('state_dict', None)) if isinstance(ck, dict) else None
        if state is None:
            raise ValueError(
                f'Checkpoint {best_path} format unexpected: keys={list(ck.keys()) if isinstance(ck, dict) else type(ck)}')
        model.load_state_dict(state, strict=True)
        model.eval()
    else:
        model, _ = train_spacetime_causal(
            # PINN版：保留 hard-constraint 结构先验与训练调度，并开启 physics + ReLoBRaLo + RAR。
            use_relobralo=True, relobralo_warmup=3750,
            w_vsmooth=0.0, n_vsmooth=0, vsmooth_mode='curvature', vsmooth_start_epoch=12000,
            epochs=30000,
            lr=0.0003,
            lr_stage1_epoch=9000,
            lr_stage2_epoch=18000,
            lr_stage1=0.0001,
            lr_stage2=5e-05,
            n_pde=4000, n_bc=1024, t_cap_start=1.0, t_cap_ramp_epochs=9000,
            end_ratio_final=0.35, end_weight_power_final=2.0, bias_power_start=2.0,
            pde_ramp_epochs=0, pde_min_fac=1.0,
            data_delay_epochs=1500, data_ramp_epochs=3000, data_min_fac=0.0,
            seep_delay_epochs=600,  seep_ramp_epochs=6000,   # [修改] delay 1200→0600，更早介入渗流面约束
            seep_min_fac=0.40, w_pde=1.0, w_leftD=20.0, w_seep=15.0,  # [修改] seep_min_fac 0.15→0.40
            w_bed=2.0, w_top=2.0, w_data=8.0, w_ic=1.0, n_ic=512,
            w_mono=0.00, mono_n=2048,
            w_wl=0.0, n_wl=1024, wl_x_max=0.01, wl_x_decay=0.5, w_wl_band=0.0,
            n_wl_band=2048, wl_z_band=2.0, wl_eps=0.25, wl_band_ramp_epochs=1500,

            # 关键：把“训练集多工况”的压力水头数据喂进去
            preloaded_field_cache=preloaded_cache,
            preloaded_val_field_cache=preloaded_val_cache,
            use_field_constraint=True, field_vs_per_epoch=0,
            # 开启浸润线数据约束（只用训练工况，预加载+稀疏采样；验证集不参与浸润线训练）
            use_data_constraint=bool(USE_PHREATIC_CONSTRAINT) and preloaded_phreatic is not None,
            phreatic_csv_path=None, phreatic_root_dir=None,
            phreatic_restrict_vs=PHREATIC_TRAIN_VS,
            phreatic_vs_per_epoch=2, phreatic_days_per_v=3, phreatic_single_v=None,
            preloaded_phreatic_cache=preloaded_phreatic,
            phreatic_left_x_max=30.0, phreatic_left_ratio=0.6, seepface_n_above=512,
            w_seepface_dir=0.0,  # 关闭左侧出逸段 Dirichlet 强化，仅保留互补型 seepage-face 约束
            w_field=10.0, n_field=-1, field_days_per_epoch=0,
            field_huber_delta=1.0, field_psi_band=2.0, field_left_x_max=80.0,
            field_left_front_ratio=0.35, field_left_strip_ratio=0.35,


            use_rar=True,
            rar_update_every=250, rar_warmup_epochs=800, rar_candidates=8000,
            rar_add=1000, rar_ratio_max=0.2, rar_freeze_epoch=18000,

            ckpt_dir=ckpt_dir, best_eval_every=600, val_mode='field',
            val_days=None, val_progress_fracs=(0.1, 0.5, 0.9),
            val_equal_weight_by_v=True,
            front_x_max=80.0
        )
        model.eval()  # 训练完进入预测阶段

    print("\n[OK] 多工况（训练集）联合训练结束。下面开始对未见工况做预测。\n")

    # =========================================================================
    # 批量遍历预测工况：自动识别"库水位下降xxmd"，批量导出压力水头/浸润线/成图
    # （融合自 联合工况成图预测.py，逻辑保持一致）
    # =========================================================================

    # ---------- 预测配置（请修改为你的实际路径） ----------
    PHREATIC_CSV_DIR = str(_PAPER_ROOT / 'outputs/PINN/Components/Soft-IC/drawdown')
    PRESSURE_ROOT_DIR_PRED = str(_PAPER_ROOT / 'outputs/PINN/Components/Soft-IC/drawdown')
    WRITE_ABS_ERROR_COL = False
    PRESSURE_SHEET_NAME = 0
    PRED_COL_NAME = "PINN_Prediction"
    ERR_COL_NAME = "Absolute_Error"
    PH_NX_PRED = 600
    PH_NZ_PRED = 240
    PH_SMOOTH_K = 9
    PH_METHOD = "scan"

    DRAW_FIGURES = True
    FIG_EVERY_N_DAYS = 1
    FIG_NX = 240
    FIG_NZ = 120
    FIG_DPI = 200
    FIG_TRUE_STYLE = 'both'
    FIG_TRUE_STRIDE = 3
    FIG_ADD_LEFT_SEEPAGE_FACE = True
    FIG_ADD_SE_LINE = False
    FIG_SE_LEVEL = 0.99
    FIG_ADD_SCAN_LINE = False

    # ---------- 辅助函数（从联合工况成图预测.py融入） ----------
    def _parse_case_info_from_name(name: str):
        """从文件/文件夹名中解析出 (direction, rate_token)"""
        s = str(name)
        pats = [
            ("drawdown", r"库水位\s*下降\s*([0-9]+(?:\.[0-9]+)?)\s*md"),
            ("rising",   r"库水位\s*上升\s*([0-9]+(?:\.[0-9]+)?)\s*md"),
            ("drawdown", r"下降\s*([0-9]+(?:\.[0-9]+)?)\s*md"),
            ("rising",   r"上升\s*([0-9]+(?:\.[0-9]+)?)\s*md"),
            ("drawdown", r"下降\s*([0-9]+(?:\.[0-9]+)?)"),  # ← 加这一行
            ("rising", r"上升\s*([0-9]+(?:\.[0-9]+)?)"),
        ]
        for direction, pat in pats:
            m = re.search(pat, s)
            if m:
                return direction, m.group(1)
        m = re.search(r"([0-9]+(?:\.[0-9]+)?)\s*m\s*/\s*d", s, flags=re.IGNORECASE)
        if m:
            direction = "drawdown" if re.search(r"下降", s) else "rising"
            return direction, m.group(1)
        return None

    def _case_key(direction, tok):
        return str(direction), round(float(tok), 6)

    def _format_v_token(v_abs):
        return f"{float(v_abs):.6f}".rstrip("0").rstrip(".")

    def _signed_v_for_model(direction, v_abs):
        v_abs = abs(float(v_abs))
        return -v_abs if str(direction) == "drawdown" else v_abs

    def _drawdown_max_day(v_abs, drawdown_dh):
        v_abs = abs(float(v_abs))
        if v_abs <= 0.0:
            return 0
        return int(math.floor(float(drawdown_dh) / v_abs + 1e-12))

    def discover_phreatic_files_pred(phreatic_dir):
        if not os.path.isdir(phreatic_dir):
            print(f"[WARN] PHREATIC_CSV_DIR not found: {phreatic_dir}")
            return {}
        cands = (glob.glob(os.path.join(phreatic_dir, "*.csv"))
                 + glob.glob(os.path.join(phreatic_dir, "*.xlsx"))
                 + glob.glob(os.path.join(phreatic_dir, "*.xls")))
        out = {}
        for fp in sorted(cands):
            info = _parse_case_info_from_name(os.path.basename(fp))
            if info is None:
                continue
            direction, tok = info
            out[_case_key(direction, tok)] = fp
        return out

    def discover_pressure_case_dirs_pred(pressure_root):
        if not os.path.isdir(pressure_root):
            print(f"[WARN] PRESSURE_ROOT_DIR not found: {pressure_root}")
            return {}
        out = {}
        for name in sorted(os.listdir(pressure_root)):
            full = os.path.join(pressure_root, name)
            if not os.path.isdir(full):
                continue
            info = _parse_case_info_from_name(name)
            if info is None:
                continue
            direction, tok = info
            out[_case_key(direction, tok)] = full
        return out

    def list_day_excels_pred(case_dir):
        files = glob.glob(os.path.join(case_dir, "*.xlsx"))
        items = []
        for fp in files:
            bn = os.path.basename(fp)
            m = re.search(r"(?:day|Day|DAY)\s*([0-9]+)", bn)
            if m:
                items.append((int(m.group(1)), fp))
                continue
            m2 = re.search(r"([0-9]+)", bn)
            if m2:
                items.append((int(m2.group(1)), fp))
        items.sort(key=lambda x: x[0])
        return items

    def read_xref_by_day_from_phreatic_file(ph_file):
        ext = os.path.splitext(ph_file)[1].lower()
        if ext == ".csv":
            df_ph = pd.read_csv(ph_file)
        elif ext in [".xlsx", ".xls"]:
            df_ph = pd.read_excel(ph_file, sheet_name=0)
        else:
            raise ValueError(f"Unsupported phreatic file: {ph_file}")
        cols_ph = {str(c).strip().lower(): c for c in df_ph.columns}
        def pick_ph(cands):
            for c in cands:
                if c.lower() in cols_ph:
                    return cols_ph[c.lower()]
            for c in df_ph.columns:
                lc = str(c).strip().lower()
                for pat in cands:
                    if pat.lower() in lc:
                        return c
            return None
        x_col_ph = pick_ph(["x", "x_m", "x (m)", "x(m)"])
        day_col_ph = pick_ph(["day", "t", "time", "day_index", "dayid"])
        if x_col_ph is None:
            raise ValueError(f"Cannot find x column in {ph_file}. Columns={list(df_ph.columns)}")
        if day_col_ph is None:
            xarr = df_ph[x_col_ph].to_numpy(dtype=float).reshape(-1)
            xarr = np.unique(np.asarray(xarr, dtype=float))
            xarr.sort()
            return None, xarr
        out_xref = {}
        for d_val, g_val in df_ph.groupby(day_col_ph):
            try:
                dd = int(float(d_val))
            except Exception:
                continue
            xarr = g_val[x_col_ph].to_numpy(dtype=float).reshape(-1)
            xarr = np.unique(np.asarray(xarr, dtype=float))
            xarr.sort()
            if xarr.size >= 2:
                out_xref[int(dd)] = xarr
        allx = df_ph[x_col_ph].to_numpy(dtype=float).reshape(-1)
        allx = np.unique(np.asarray(allx, dtype=float))
        allx.sort()
        return out_xref if len(out_xref) > 0 else None, allx

    def ensure_dir(p):
        os.makedirs(p, exist_ok=True)

    # ---------- 开始批量预测 ----------
    drawdown_dh = float(DRAWDOWN_DH)
    ph_files = discover_phreatic_files_pred(PHREATIC_CSV_DIR)
    pr_dirs = discover_pressure_case_dirs_pred(PRESSURE_ROOT_DIR_PRED)

    keys = sorted(set(ph_files.keys()) & set(pr_dirs.keys()), key=lambda x: (x[0], x[1]))
    missing_ph = sorted(set(pr_dirs.keys()) - set(ph_files.keys()), key=lambda x: (x[0], x[1]))
    missing_pr = sorted(set(ph_files.keys()) - set(pr_dirs.keys()), key=lambda x: (x[0], x[1]))

    print(f"[INFO] Found phreatic files: {len(ph_files)}")
    print(f"[INFO] Found pressure case dirs: {len(pr_dirs)}")
    print(f"[INFO] Matched prediction cases (will run): {len(keys)}  Cases={keys}")
    if missing_ph:
        print(f"[WARN] These pressure cases have NO phreatic file: {missing_ph}")
    if missing_pr:
        print(f"[WARN] These phreatic files have NO pressure folder: {missing_pr}")

    ensure_dir(OUTPUT_ROOT_DIR)

    # =====================================================================
    # 数据接口说明（供外部调用 / 二次开发）：
    #   - 预测压力水头：
    #     psi = model(x_tensor, z_tensor, t_tensor, v_tensor)
    #     或调用 append_pinn_prediction_to_pressure_head_excel() 批量写 Excel
    #   - 预测浸润线：
    #     xp, zp = predict_phreatic_line(model, t_val=天数, v_val=速率)
    #     或调用 export_predicted_phreatic_to_excel() 写 Excel
    # =====================================================================

    for direction, vk in keys:
        v_abs = float(vk)
        v_tok = _format_v_token(v_abs)
        signed_v = _signed_v_for_model(direction, v_abs)
        case_prefix = "库水位下降" if direction == "drawdown" else "库水位上升"

        case_out_dir = os.path.join(OUTPUT_ROOT_DIR, f"{case_prefix}{v_tok}md预测情况")
        out_pressure_dir = os.path.join(case_out_dir, "压力水头预测")
        out_phreatic_dir = os.path.join(case_out_dir, "浸润线预测")
        out_metrics_dir = os.path.join(case_out_dir, "metrics")
        out_fig_dir = os.path.join(case_out_dir, 'figures')
        ensure_dir(out_pressure_dir)
        ensure_dir(out_phreatic_dir)
        ensure_dir(out_metrics_dir)
        ensure_dir(out_fig_dir)

        ph_path = ph_files[(direction, vk)]
        pr_dir = pr_dirs[(direction, vk)]

        # 构建真值浸润线缓存（用于对比成图）
        true_ph_cache = {}
        try:
            true_ph_cache = build_phreatic_cache_from_table(ph_path)
        except Exception as e:
            print(f"[WARN] Cannot build true phreatic cache from {ph_path}: {e}")
            true_ph_cache = {}

        print("\n" + "=" * 80)
        print(f"[CASE] {case_prefix}{v_tok}md")
        print(f"       signed_v    = {signed_v}")
        print(f"       phreatic_in = {ph_path}")
        print(f"       pressure_in = {pr_dir}")
        print(f"       out_dir     = {case_out_dir}")

        day_xlsx_list = list_day_excels_pred(pr_dir)
        if not day_xlsx_list:
            print(f"[WARN] No Day*.xlsx found in: {pr_dir}  -> skip this case.")
            continue

        original_days = [d for d, _ in day_xlsx_list]
        if direction == "drawdown":
            day_max = _drawdown_max_day(v_abs, drawdown_dh)
            day_xlsx_list = [(d, fp) for d, fp in day_xlsx_list if int(d) <= int(day_max)]
            filtered_days = [d for d, _ in day_xlsx_list]
            print(f"[INFO] Drawdown day cap = floor({drawdown_dh:g}/{v_abs:g}) = {day_max}")
            print(f"[INFO] Days before truncation = {original_days[:12]}{'...' if len(original_days) > 12 else ''} (n={len(original_days)})")
            print(f"[INFO] Days after  truncation = {filtered_days[:12]}{'...' if len(filtered_days) > 12 else ''} (n={len(filtered_days)})")
            if not day_xlsx_list:
                print(f"[WARN] After truncation, no valid days remain for {case_prefix}{v_tok}md -> skip.")
                continue
        else:
            print(f"[INFO] Days available = {original_days[:12]}{'...' if len(original_days) > 12 else ''} (n={len(original_days)})")

        days = [d for d, _ in day_xlsx_list]

        # ---- A) 批量导出压力水头预测 Excel ----
        pressure_metrics = []
        for day, in_xlsx in day_xlsx_list:
            out_xlsx = os.path.join(out_pressure_dir, f"Day{day}_with_pred.xlsx")
            try:
                met = append_pinn_prediction_to_pressure_head_excel(
                    model, in_xlsx=in_xlsx, out_xlsx=out_xlsx,
                    day=int(day), v_val=float(signed_v),
                    sheet_name=PRESSURE_SHEET_NAME,
                    pred_col=PRED_COL_NAME, err_col=ERR_COL_NAME,
                    write_abs_error=bool(WRITE_ABS_ERROR_COL), batch_size=16384)
                pressure_metrics.append(met)
                msg = f"[PRESS] Day{day:>3d} -> {out_xlsx}"
                if isinstance(met, dict) and ("mae" in met):
                    msg += f" | MAE={met['mae']:.4e} RMSE={met['rmse']:.4e} MAX={met['max_abs']:.4e} R2={met['r2']:.4f}"
                print(msg)
            except Exception as e:
                print(f"[WARN] Pressure excel failed Day{day}: {e}")

        if pressure_metrics:
            try:
                pd.DataFrame(pressure_metrics).to_csv(
                    os.path.join(out_metrics_dir, f"pressure_metrics_{direction}_v{v_tok}.csv"),
                    index=False, encoding="utf-8-sig")
            except Exception as e:
                print(f"[WARN] Write pressure metrics csv failed: {e}")

        # ---- B) 批量导出浸润线预测 Excel ----
        try:
            xref_by_day, xref_global = read_xref_by_day_from_phreatic_file(ph_path)
        except Exception as e:
            print(f"[WARN] Cannot parse phreatic x_ref from {ph_path}: {e}")
            xref_by_day, xref_global = None, np.linspace(0.0, float(DOMAIN_L), 401)

        ph_rows = []
        for day in days:
            x_ref = xref_global
            if isinstance(xref_by_day, dict) and (int(day) in xref_by_day):
                x_ref = xref_by_day[int(day)]
            out_ph_xlsx = os.path.join(out_phreatic_dir, f"PRED_phreatic_Day{int(day)}.xlsx")
            try:
                export_predicted_phreatic_to_excel(
                    model, day=int(day), v_val=float(signed_v),
                    x_ref=x_ref, out_path=out_ph_xlsx,
                    method=PH_METHOD, nx_pred=int(PH_NX_PRED),
                    nz_pred=int(PH_NZ_PRED), smooth_k=int(PH_SMOOTH_K))
                print(f"[PHRE] Day{int(day):>3d} -> {out_ph_xlsx}")
            except Exception as e:
                print(f"[WARN] Phreatic export failed Day{day}: {e}")

            # ---- B-2) 逐日浸润线误差评估（真值 vs 预测）----
            if isinstance(true_ph_cache, dict) and (int(day) in true_ph_cache):
                try:
                    mphi = eval_phreatic_against_cache(
                        model, day_index=int(day), t_eval=float(day),
                        device_unused=None, ph_cache=true_ph_cache,
                        v_val=float(signed_v), n_x=401, n_z=801,
                        method=PH_METHOD, front_x_max=80.0)
                    if mphi is not None:
                        ph_rows.append({'day': int(day), **mphi})
                        print(f"[PH]  Day{int(day):3d} MAE={mphi['mae']:.4e} RMSE={mphi['rmse']:.4e} "
                              f"MAX={mphi['max_abs']:.4e} R2={mphi['r2']:.4f} (n={mphi['n']})")
                        try:
                            out_ph_vs = os.path.join(out_phreatic_dir,
                                                     f"Phreatic_Day{int(day)}_pred_vs_true.xlsx")
                            mtab = export_phreatic_pred_vs_true_to_excel(
                                model, true_ph_cache, day=int(day),
                                v_val=float(signed_v), out_xlsx=out_ph_vs,
                                n_x=401, n_z=801, method=PH_METHOD)
                            if mtab is not None:
                                print(f"[PH-XLSX] Day{int(day)} -> {out_ph_vs} "
                                      f"| MAX|Δz|={mtab['max_abs']:.3f} m at x={mtab['max_x']:.2f}")
                        except Exception as e:
                            print(f"[WARN] Phreatic vs-true excel failed Day{day}: {e}")
                except Exception as e:
                    print(f"[WARN] Phreatic eval failed Day{day}: {e}")

            # ---- C) 批量成图（复用 plot_cloud_and_phreatic） ----
            if bool(DRAW_FIGURES) and (int(day) % int(max(1, FIG_EVERY_N_DAYS)) == 0):
                try:
                    true_line = None
                    if isinstance(true_ph_cache, dict):
                        true_line = true_ph_cache.get(int(day), None)
                    fig_path = os.path.join(out_fig_dir, f"Day{int(day)}_psi_phreatic.png")
                    plot_cloud_and_phreatic(
                        model, t_val=float(day), v_val=float(signed_v),
                        nx=int(FIG_NX), nz=int(FIG_NZ), method=PH_METHOD,
                        true_line=true_line, true_style=str(FIG_TRUE_STYLE),
                        true_stride=int(FIG_TRUE_STRIDE),
                        add_left_seepage_face=bool(FIG_ADD_LEFT_SEEPAGE_FACE),
                        add_se_line=bool(FIG_ADD_SE_LINE), se_level=float(FIG_SE_LEVEL),
                        add_scan_line=bool(FIG_ADD_SCAN_LINE), psi_level=0.0,
                        save_path=fig_path, show=False, dpi=int(FIG_DPI))
                    print(f"[FIG ] Day{int(day):>3d} -> {fig_path}")
                except Exception as e:
                    print(f"[WARN] Figure failed Day{day}: {e}")

        if ph_rows:
            try:
                pd.DataFrame(ph_rows).to_csv(
                    os.path.join(out_metrics_dir, f"phreatic_metrics_{direction}_v{v_tok}.csv"),
                    index=False, encoding="utf-8-sig")
                print(f"[METRICS] Phreatic metrics saved -> {out_metrics_dir}")
            except Exception as e:
                print(f"[WARN] Write phreatic metrics csv failed: {e}")

        print(f"[DONE] case {case_prefix}{v_tok}md finished.")

    print("\n[DONE] 全部预测工况处理完毕。")
