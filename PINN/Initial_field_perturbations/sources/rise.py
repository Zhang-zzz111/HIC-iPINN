# -*- coding: utf-8 -*-
from __future__ import annotations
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

# =====================================================================
# 全局常量
# =====================================================================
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
H_START = 145.0
H2 = 157.0

T_MAX = 30.0
RIGHT_DECAY = 25.0

H_TARGET = 175.0
V_MIN    = 1.0
V_MAX    = 4.5
_DELTAH_TARGET = float(H_TARGET) - float(H_START)  # 30m

# ---- 内点采样偏置（对齐下降代码：左右两端各50m密集采样）----
# 下降: ACTIVE_ZONE=50, BIAS_RATIO=0.7  →  70%采样点集中在左右各50m
ACTIVE_ZONE = 50.0
BIAS_RATIO  = 0.7
WT_BAND     = 8.0
WT_RATIO    = 0.55
LEFT_BAND   = 12.0
LEFT_BAND_RATIO = 0.8

# Bed-hotspot sampling / sign-aware bed flux penalty (rise-specific)
# Current rise-case bed issue: early/mid-stage outward leakage over the middle-left bed,
# with a smaller secondary residue near the left side at late times.
BED_HOT_XMIN = 120.0
BED_HOT_XMAX = 230.0
BED_HOT_RATIO = 0.60
BED_FAST_V_POWER = 2.0
BED_END_RATIO_MIN = 0.45
BED_BIAS_POWER_MIN = 1.50
# Middle-left anchors and earlier-time emphasis for rise cases
BED_MID_ANCHORS = (130.0, 160.0, 190.0, 220.0)
BED_ANCHOR_RATIO = 0.18
BED_SLOW_MID_RATIO = 0.35
BED_SLOW_V_ABS_MAX = 2.0
BED_SLOW_S_MIN = 0.20
BED_SLOW_S_MAX = 0.70
BED_FAST_S_MIN = 0.12
BED_FAST_S_MAX = 0.60
# Secondary late-time left-side residue coverage
BED_LEFT_LATE_RATIO = 0.25
BED_LEFT_LATE_XMIN = 30.0
BED_LEFT_LATE_XMAX = 90.0
BED_LEFT_LATE_ANCHORS = (35.0, 55.0, 75.0)
BED_LEFT_LATE_ANCHOR_RATIO = 0.12
BED_LEFT_LATE_VMIN = 2.0
BED_LEFT_LATE_S_MIN = 0.82
BED_LEFT_LATE_S_MAX = 1.00
# Current dominant error is positive q_n (outward leakage), but late-time negative residue remains.
BED_NEG_W = 0.60
BED_POS_W = 1.00
# Small two-sided stabilizer to avoid bed loss jumping to exact zero on unlucky batches.
BED_STAB_W = 0.05



# ---- 左边界动态采样密度 ----
LEFT_BC_DYNAMIC_DENSITY = True
LEFT_BC_PILOT_N         = 256
LEFT_BC_SUB_SCALE_MIN   = 0.75
LEFT_BC_SUB_SCALE_MAX   = 2.50
LEFT_BC_EXP_SCALE_MIN   = 0.50
LEFT_BC_EXP_SCALE_MAX   = 1.50

# ---- 训练侧困难样本/区域课程 ----
FIELD_HARD_RATIO_MAX = 0.40
FIELD_HARD_TOPK_ADD = 128
FIELD_HARD_POOL_MAX = 1536
# 早期更多把 PDE 点放到左侧与内部干舌区，后期逐步回到更均匀的全域
PDE_FOCUS_RATIO_EARLY = 0.80
PDE_FOCUS_RATIO_LATE  = 0.55
PDE_X_BIAS_RATIO_EARLY = 0.90
PDE_X_BIAS_RATIO_LATE  = 0.75
DATA_FAC_PRE_FULL_CAP = 0.55

# 兼容保留：训练主线已不再使用模型自提浸润线采样，但保留这些常量以兼容旧的评估/辅助函数。
SELF_FOCUS_X_N = 161
SELF_FOCUS_Z_N = 321
SELF_FOCUS_UPDATE_EVERY = 50
SELF_FOCUS_EMA = 0.70
SELF_FOCUS_V_GRID_N = 5
SELF_FOCUS_S_GRID = (0.08, 0.18, 0.35, 0.55, 0.75, 0.92)


def Tend_of_v(v: torch.Tensor) -> torch.Tensor:
    """
    每工况连续持续时间（天）：T_end = (H_TARGET - H_START) / |v|

    训练中的物理时间窗、时间归一化、左边界库水位截断，都使用连续 T_end(v)，
    不再对 v 做 floor 台阶离散。这样 v -> T_end(v) 是连续映射，更利于参数化泛化。

    注意：Excel/GeoStudio 的 DayN 文件与按天评估仍然可以继续使用整数天口径；
    这里只改训练内的“物理时间”。
    """
    vv = torch.abs(v.to(device=device, dtype=torch.float32)).clamp_min(1e-12)
    t_end = torch.full_like(vv, _DELTAH_TARGET) / vv
    return torch.clamp(t_end, min=1.0).detach()

def Hres_of_t_v(t: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """
    左侧库水位：H(t)=H_START + v*t；当 t >= T_end(v) 后保持在 H_end(v)=H_TARGET。

    这里的 T_end(v) 与训练一致，采用连续 30/|v|，不做 floor 离散。
    """
    t_ = t.to(device=device, dtype=torch.float32)
    v_ = v.to(device=device, dtype=torch.float32)

    H = float(H_START) + v_ * t_
    t_end = Tend_of_v(v_)                       # (N,1)
    H_end = float(H_START) + v_ * t_end         # 每个 v 自己的终点水位

    H0 = torch.full_like(H_end, float(H_START))
    H_lo = torch.minimum(H0, H_end)
    H_EXTRAP = 36.0
    H_hi = torch.full_like(H_end, float(H_START) + H_EXTRAP)
    return torch.clamp(H, min=H_lo, max=H_hi)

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
STEADY_CKPT_PATH = r"G:\Software\Pycharm\Project1\3.24上升\修改VG函数\初始浸润场\steady_init_t0_fullLeftzubnzgg.pt"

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


def _to_numpy_1d(x, dtype=np.float64):
    # Safely convert a tensor/array-like to a 1D NumPy array on CPU.
    if torch.is_tensor(x):
        x = x.detach().cpu().numpy()
    return np.asarray(x, dtype=dtype).reshape(-1)




def vg_storage_M(psi: torch.Tensor) -> torch.Tensor:
    """Analytical VG specific moisture capacity M(psi) = dtheta/dpsi + Ss (saturated)."""
    a_kpa = VG['a_kpa']
    n     = VG['n']
    m     = VG['m']
    ts    = VG['theta_s']
    tr    = VG['theta_r']
    suction_m        = F.softplus(-psi, beta=float(SOFTPLUS_BETA_SUC))
    dsuctionm_dpsi   = -torch.sigmoid(-float(SOFTPLUS_BETA_SUC) * psi)
    suction_kpa      = suction_m * float(KPA_PER_M)
    dsuctionkpa_dpsi = dsuctionm_dpsi * float(KPA_PER_M)
    Y          = suction_kpa / float(a_kpa)
    X          = Y.pow(float(n)) + 1e-12
    Se_unsat   = (1.0 + X).pow(-float(m))
    dX_dpsi    = float(n) * Y.pow(float(n) - 1.0) * (1.0 / float(a_kpa)) * dsuctionkpa_dpsi
    dSe_dX     = -float(m) * (1.0 + X).pow(-float(m) - 1.0)
    dSe_dpsi_u = dSe_dX * dX_dpsi
    is_sat       = torch.sigmoid(float(SAT_BLEND_K) * psi)
    dis_sat_dpsi = float(SAT_BLEND_K) * is_sat * (1.0 - is_sat)
    Se_unsat     = torch.clamp(Se_unsat, 0.0, 1.0)
    dSe_dpsi     = (1.0 - is_sat) * dSe_dpsi_u + dis_sat_dpsi * (1.0 - Se_unsat)
    C = float(ts - tr) * dSe_dpsi
    C = torch.clamp(C, min=1e-10)
    M = C + is_sat * float(Ss)
    return torch.clamp(M, min=float(M_FLOOR))


def K_from_table(psi: torch.Tensor,
                 Ks: float = VG['Ks'],
                 a_kpa: float = VG['a_kpa'],
                 n: float = VG['n'],
                 m: float = VG['m']) -> torch.Tensor:
    """GeoStudio-table-consistent unsaturated K(psi), interpolated in log(K) space.

    Notes
    -----
    1) The retention side theta(psi) is already well matched by the current VG parameters.
    2) The main mismatch was on the unsaturated conductivity branch, which was too conductive
       under the smooth VG-Mualem formula and led to overly fast inward wetting.
    3) We therefore keep the saturated branch as K=Ks for psi>=0, and use a monotone
       table interpolation for psi<0.
    """
    suction_m = F.softplus(-psi, beta=float(SOFTPLUS_BETA_SUC))
    suction_kpa = suction_m * float(KPA_PER_M)

    xp = _GEO_K_TABLE_SUCTION_KPA.to(device=psi.device, dtype=psi.dtype)
    yp = _GEO_K_TABLE_LOG_MPD.to(device=psi.device, dtype=psi.dtype)

    s = torch.clamp(suction_kpa, min=float(xp[0].item()), max=float(xp[-1].item()))
    s_flat = s.reshape(-1)
    idx = torch.bucketize(s_flat, xp)
    idx = torch.clamp(idx, 1, xp.numel() - 1)

    x0 = xp[idx - 1]
    x1 = xp[idx]
    y0 = yp[idx - 1]
    y1 = yp[idx]
    w = (s_flat - x0) / (x1 - x0 + 1e-12)
    logk = y0 + w * (y1 - y0)
    k_unsat = torch.exp(logk).reshape_as(psi)
    k_sat = torch.full_like(psi, float(Ks))
    return torch.where(psi >= 0.0, k_sat, k_unsat)




def _left_boundary_lengths_from_H(H: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return submerged / exposed lengths on the left boundary for a given reservoir level H."""
    bed0 = float(Z0_BED)
    top0 = float(Z_TOP)
    total = max(top0 - bed0, 1e-12)
    Hc = torch.clamp(H, min=bed0, max=top0)
    L_sub = torch.clamp(Hc - bed0, min=0.0, max=total)
    L_exp = torch.clamp(top0 - Hc, min=0.0, max=total)
    return L_sub, L_exp

def _dynamic_left_bc_count(n_ref: int, seg_len: torch.Tensor, ref_len: float, *,
                           scale_min: float, scale_max: float, pilot_n: Optional[int] = None) -> int:
    """Scale boundary collocation count with active segment length while keeping point-density roughly constant."""
    n_ref = max(1, int(n_ref))
    if not bool(LEFT_BC_DYNAMIC_DENSITY):
        return n_ref
    ref_len = max(float(ref_len), 1e-12)
    if seg_len is None:
        return n_ref
    try:
        mean_len = float(seg_len.detach().mean().item())
    except Exception:
        return n_ref
    scale = mean_len / ref_len
    scale = float(np.clip(scale, float(scale_min), float(scale_max)))
    return max(1, int(round(n_ref * scale)))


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


def sample_bed_boundary_hotspot_parametric(n, t0, t1, *, hotspot_ratio: float = BED_HOT_RATIO,
                                           hotspot_xmin: float = BED_HOT_XMIN,
                                           hotspot_xmax: float = BED_HOT_XMAX,
                                           fast_v_power: float = BED_FAST_V_POWER,
                                           end_ratio: float = BED_END_RATIO_MIN,
                                           bias_power: float = BED_BIAS_POWER_MIN,
                                           anchor_ratio: float = BED_ANCHOR_RATIO,
                                           mid_anchors: tuple[float, ...] = BED_MID_ANCHORS,
                                           slow_mid_ratio: float = BED_SLOW_MID_RATIO,
                                           slow_v_abs_max: float = BED_SLOW_V_ABS_MAX,
                                           slow_s_min: float = BED_SLOW_S_MIN,
                                           slow_s_max: float = BED_SLOW_S_MAX):
    """Bed-only sampler for rise cases with two targeted modes.

    Mode A (main): early/mid-stage middle-left hotspot, matching the current dominant
    outward-leakage error band around x≈120–210 m and frac≈0.12–0.50.

    Mode B (secondary): late-time left-side residue, covering the smaller remaining
    negative-flux cluster near the left bed at frac≈0.82–1.00.
    """
    n = int(n)
    n = max(1, n)

    def _sample_v_range(v_lo: float, v_hi: float, *, toward_fast: bool) -> torch.Tensor:
        v_lo = float(max(float(V_MIN), min(float(V_MAX), v_lo)))
        v_hi = float(max(v_lo, min(float(V_MAX), v_hi)))
        u = torch.rand(1, 1, device=device)
        if toward_fast:
            u = u.pow(float(max(fast_v_power, 1e-6)))
            return float(V_MAX) - (float(V_MAX) - v_lo) * u
        return v_lo + (v_hi - v_lo) * u

    def _sample_t_from_s(v0: torch.Tensor, s_lo: float, s_hi: float, *, toward_end: bool) -> torch.Tensor:
        t_end = Tend_of_v(v0)
        s_lo = float(max(0.0, min(1.0, s_lo)))
        s_hi = float(max(s_lo + 1e-6, min(1.0, s_hi)))
        t_lo = torch.maximum(torch.full_like(t_end, float(t0)), s_lo * t_end)
        t_hi = torch.minimum(torch.full_like(t_end, float(t1)), s_hi * t_end)
        t_hi = torch.maximum(t_hi, t_lo)
        if toward_end:
            u_t = 1.0 - torch.rand(1, 1, device=device).pow(float(max(bias_power, BED_BIAS_POWER_MIN)))
        else:
            # Mild front/mid preference inside the narrowed window.
            u_t = torch.rand(1, 1, device=device).pow(1.15)
        return t_lo + u_t * (t_hi - t_lo)

    use_left_late = bool(torch.rand(1, device=device).item() < float(BED_LEFT_LATE_RATIO))
    if use_left_late:
        v0 = _sample_v_range(BED_LEFT_LATE_VMIN, float(V_MAX), toward_fast=True)
        t0_sample = _sample_t_from_s(v0, BED_LEFT_LATE_S_MIN, BED_LEFT_LATE_S_MAX, toward_end=True)
        local_xmin = float(BED_LEFT_LATE_XMIN)
        local_xmax = float(BED_LEFT_LATE_XMAX)
        local_anchors = BED_LEFT_LATE_ANCHORS
        local_anchor_ratio = float(BED_LEFT_LATE_ANCHOR_RATIO)
    else:
        use_slow_mid = bool(torch.rand(1, device=device).item() < float(slow_mid_ratio))
        if use_slow_mid:
            v0 = _sample_v_range(float(V_MIN), float(abs(slow_v_abs_max)), toward_fast=False)
            t0_sample = _sample_t_from_s(v0, slow_s_min, slow_s_max, toward_end=False)
        else:
            v_fast_lo = max(float(V_MIN), min(float(V_MAX), float(abs(slow_v_abs_max))))
            v0 = _sample_v_range(v_fast_lo, float(V_MAX), toward_fast=True)
            t0_sample = _sample_t_from_s(v0, BED_FAST_S_MIN, BED_FAST_S_MAX, toward_end=False)
        local_xmin = float(hotspot_xmin)
        local_xmax = float(hotspot_xmax)
        local_anchors = mid_anchors
        local_anchor_ratio = float(anchor_ratio)

    n_anchor = int(round(local_anchor_ratio * n))
    n_anchor = max(0, min(n, n_anchor))
    n_hot = int(round(float(hotspot_ratio) * max(0, n - n_anchor)))
    n_hot = max(0, min(n - n_anchor, n_hot))
    n_glb = n - n_anchor - n_hot

    x_parts = []
    if n_anchor > 0:
        anchors = torch.tensor(list(local_anchors), device=device, dtype=torch.float32).view(-1, 1)
        anchors = torch.clamp(anchors, 0.0, float(DOMAIN_L))
        rep = int(math.ceil(n_anchor / max(1, anchors.shape[0])))
        xa = anchors.repeat(rep, 1)[:n_anchor]
        x_parts.append(xa)
    if n_hot > 0:
        xh_lo = float(max(0.0, local_xmin))
        xh_hi = float(min(float(DOMAIN_L), local_xmax))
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



def _default_dry_tongue_center(x: torch.Tensor, t: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Stable PDE focus band over the left-inner dry tongue for rise cases.

    The target error zone is not the phreatic line itself, but the unsaturated band above it
    on the left-inner side, where the current model tends to lose suction too early.
    """
    zb = z_bed(x)
    zt = z_top(x)
    H = Hres_of_t_v(t, v)

    z_left_near = torch.clamp(H + 14.0, min=zb + 3.0, max=zt - 3.0)
    z_left_mid = torch.clamp(H + 9.0, min=zb + 3.0, max=zt - 3.0)
    z_bg = 0.5 * (zb + zt)

    return torch.where(
        x <= 40.0,
        z_left_near,
        torch.where(x <= 90.0, z_left_mid, z_bg)
    )


def sample_interior_day_parametric(n, t0, t1, focus_line=None, end_ratio=0.8, bias_power=1.0, v=None,
                                   require_grad_v: bool = True, focus_ratio: Optional[float] = None,
                                   x_bias_ratio: Optional[float] = None):
    """Interior sampling for the parametric PINN.

    focus_line can be:
      - None: geometry-neutral mid-thickness band
      - (xk, zk): explicit curve
      - {'mode': 'self_cache', ...}: model-self-derived phreatic cache
    """
    n = int(n)
    if v is None:
        v = float(V_MIN) + torch.rand(n, 1, device=device) * (float(V_MAX) - float(V_MIN))
    else:
        v = v.to(device=device, dtype=torch.float32).view(n, 1)

    t = sample_t_day_given_v(n, t0, t1, v, end_ratio=end_ratio, bias_power=bias_power)
    fr = float(WT_RATIO if focus_ratio is None else np.clip(float(focus_ratio), 0.0, 0.95))
    xb = float(BIAS_RATIO if x_bias_ratio is None else np.clip(float(x_bias_ratio), 0.0, 0.98))
    n_focus = int(round(n * fr))
    n_uni = max(0, n - n_focus)

    x_u = get_biased_x(n_uni, ratio=xb)
    zb_u = z_bed(x_u)
    zt_u = z_top(x_u)
    z_u = zb_u + torch.rand(n_uni, 1, device=device) * (zt_u - zb_u) if n_uni > 0 else torch.zeros(0, 1, device=device)

    x_f = get_biased_x(n_focus, ratio=xb) if n_focus > 0 else torch.zeros(0, 1, device=device)
    t_f = t[:n_focus]
    v_f = v[:n_focus]
    if n_focus > 0:
        if isinstance(focus_line, dict) and str(focus_line.get('mode', '')).lower() == 'self_cache':
            z_center = _focus_cache_z_center(x_f, t_f, v_f, focus_line)
        elif focus_line is not None:
            xk, zk = focus_line
            xk = xk.view(-1).to(device=device, dtype=torch.float32)
            zk = zk.view(-1).to(device=device, dtype=torch.float32)
            z_center = interp1d_torch(x_f, xk, zk)
        else:
            z_center = _default_dry_tongue_center(x_f, t_f, v_f)
        zb_f = z_bed(x_f)
        zt_f = z_top(x_f)
        z_f = z_center + (2.0 * torch.rand(n_focus, 1, device=device) - 1.0) * WT_BAND
        z_f = torch.max(torch.min(z_f, zt_f), zb_f)
    else:
        z_f = torch.zeros(0, 1, device=device)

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


def end_weight(t, t0, t1, power=2.0):
    if t1 <= t0:
        return torch.ones_like(t)
    s = (t - float(t0)) / (float(t1) - float(t0) + 1e-12)
    s = torch.clamp(s, 0.0, 1.0)
    return s.pow(power)


def end_weight_parametric(t: torch.Tensor, t0: float, t1: float, v: torch.Tensor,
                          power: float = 2.0, mid_w: float = 0.4) -> torch.Tensor:
    """Causal/end-of-window weight with mid-time bell compensation.

    Each sample uses its own t_hi = min(t1, Tend(v)) to avoid systematic
    down-weighting of fast-rise scenarios.
    Final weight = s^power + mid_w * 4*s*(1-s)
    The bell peaks at s=0.5 (mid-scenario), compensating the phase of
    most rapid phreatic rise which is otherwise under-weighted.
    """
    if t1 <= t0:
        return torch.ones_like(t)
    with torch.no_grad():
        t_end = Tend_of_v(v)
    t1_t = torch.full_like(t, float(t1))
    t_hi = torch.minimum(t1_t, t_end)
    denom = (t_hi - float(t0)).clamp_min(1e-12)
    s = (t - float(t0)) / denom
    s = torch.clamp(s, 0.0, 1.0)
    w_end = s.pow(float(power))
    w_mid = 4.0 * s * (1.0 - s)   # bell peak at s=0.5
    return w_end + float(mid_w) * w_mid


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
        """IC gate：以归一化场景进度 s = t / T_end(v) 为基准（v已知时）。

        【修改说明 v2】
        原版使用绝对时间 tau=2 天：对慢速工况（v=1, T_end=30天）合理，
        但对快速工况（v=4.5, T_end=6.7天）的 day1 仅 g=0.39，导致网络
        修正项在早期被过度压制，产生高达 2.5m 的左边界 Dirichlet 误差。

        新版改为归一化进度：g(s) = 1 - exp(-s / alpha)，alpha=0.12。
        - s=0 时 g=0（纯初始场，硬约束 t=0 条件）
        - s=12% 时 g≈0.63（所有工况在进度轴上同步解锁修正能力）
        - s=50% 时 g≈0.98（修正项几乎完全开放）
        各速率工况在归一化轴上行为一致，根治高速工况早期边界误差。

        当 v=None 时退化为绝对时间版本，保持向后兼容。
        """
        if self.t1 <= self.t0:
            return torch.zeros_like(t)

        # ---- 主分支：归一化进度（exp模式 + v已知）----
        if self.g_mode in ['exp', 'exponential'] and v is not None:
            # alpha：归一化进度轴上的衰减常数，固定为 0.12
            # （g_tau 旧值若仍为 2.0 等绝对时间量，自动折算为 0.12）
            raw_tau = float(getattr(self, 'g_tau', 2.0))
            alpha = raw_tau if raw_tau < 1.0 else 0.12
            alpha = max(alpha, 1e-6)

            t_end = Tend_of_v(v)                             # (n,1) 每工况自身终点天数
            s = torch.clamp(t / (t_end + 1e-12), 0.0, 1.0)  # 归一化进度 ∈ [0,1]
            g = 1.0 - torch.exp(-s / alpha)
            return torch.clamp(g, 0.0, 1.0)

        # ---- 兜底分支：无 v 时退化为绝对时间版本（向后兼容）----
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
        ts = 2.0 * s - 1.0
        ts = torch.clamp(ts, -1.0, 3.0)

        # 3) Normalize scenario parameter v to [-1, 1]
        v_min, v_max = float(V_MIN), float(V_MAX)
        vs = 2.0 * (v - v_min) / (v_max - v_min + 1e-12) - 1.0

        # 4) Neural correction term Δψ with right-boundary hard decay
        N = self.net(torch.cat([xs, zs, ts, vs], dim=1))
        delta = PSI_RANGE * torch.tanh(N)
        d_right = torch.clamp(self.x1 - x, min=0.0)
        fac_right = 1.0 - torch.exp(-d_right / float(RIGHT_DECAY))
        delta = delta * fac_right

        # 5) Hard constraint: ψ(t=0)=base; ramp in correction with g(t,v)
        # v 传入 g 以启用归一化进度版本，消除高速工况早期边界误差
        psi = base + self.g(t, v) * delta
        return torch.clamp(psi, -CLAMP_BC, CLAMP_BC)


PDE_SCALE = 400.0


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


def huber_per_elem(e, delta=1.0):
    a = e.abs()
    return torch.where(a <= delta, 0.5 * a * a, delta * (a - 0.5 * delta))


CLAMP_QN = 10.0 * VG['Ks']
K_EPS = 0.0001


def loss_pde_day(model, n, t0, t1, focus_line=None, rar_buffer=None, rar_ratio=0.35, end_ratio=0.8, bias_power=1.0,
                 w_power=2.0, pde_scale=None, return_both: bool = False,
                 focus_ratio: Optional[float] = None, x_bias_ratio: Optional[float] = None):
    if rar_buffer is not None and len(rar_buffer) > 0 and (rar_ratio > 0.0):
        n_rar = int(n * rar_ratio)
        n_rand = n - n_rar
        pack = rar_buffer.sample(n_rar)
        if pack is None:
            x, z, t, v = sample_interior_day_parametric(n, t0, t1, focus_line=focus_line, end_ratio=end_ratio,
                                                        bias_power=bias_power, v=None, require_grad_v=True,
                                                        focus_ratio=focus_ratio, x_bias_ratio=x_bias_ratio)
        else:
            xr, zr, tr, vr = pack[0], pack[1], pack[2], pack[3]
            xu, zu, tu, vu = sample_interior_day_parametric(n_rand, t0, t1, focus_line=focus_line, end_ratio=end_ratio,
                                                            bias_power=bias_power, v=None, require_grad_v=True,
                                                            focus_ratio=focus_ratio, x_bias_ratio=x_bias_ratio)
            x = torch.cat([xu, xr], dim=0); z = torch.cat([zu, zr], dim=0)
            t = torch.cat([tu, tr], dim=0); v = torch.cat([vu, vr], dim=0)
            idx = torch.randperm(x.shape[0], device=device)
            x, z, t, v = (x[idx], z[idx], t[idx], v[idx])
    else:
        x, z, t, v = sample_interior_day_parametric(n, t0, t1, focus_line=focus_line, end_ratio=end_ratio,
                                                    bias_power=bias_power, v=None, require_grad_v=True,
                                                    focus_ratio=focus_ratio, x_bias_ratio=x_bias_ratio)
    res = pde_residual(model, x, z, t, v)
    w = end_weight_parametric(t, t0, t1, v, power=w_power)
    scale = float(PDE_SCALE if pde_scale is None else pde_scale)
    r_scaled = res * scale
    L_scaled = torch.mean(w * huber_per_elem(r_scaled, delta=1.0))
    if return_both:
        L_raw = torch.mean(w * huber_per_elem(res, delta=1.0))
        return L_scaled, L_raw
    return L_scaled



def loss_left_submerged_dirichlet(model, n, t0, t1, end_ratio=0.8, bias_power=1.0, w_power=2.0):
    n_ref = int(n)

    # Use a short pilot draw to estimate the current active Dirichlet length on x=0,
    # then scale collocation count so that points-per-meter stay roughly constant.
    pilot_n = max(32, min(int(LEFT_BC_PILOT_N), n_ref))
    v_p = V_MIN + torch.rand(pilot_n, 1, device=device) * (V_MAX - V_MIN)
    t_p = sample_t_day_given_v(pilot_n, t0, t1, v_p, end_ratio=end_ratio, bias_power=bias_power)
    H_p = Hres_of_t_v(t_p, v_p)
    L_sub_p, _ = _left_boundary_lengths_from_H(H_p)
    n_eff = _dynamic_left_bc_count(
        n_ref, L_sub_p, ref_len=float(H_START - Z0_BED),
        scale_min=float(LEFT_BC_SUB_SCALE_MIN), scale_max=float(LEFT_BC_SUB_SCALE_MAX)
    )

    x = torch.zeros(n_eff, 1, device=device)
    v = V_MIN + torch.rand(int(n_eff), 1, device=device) * (V_MAX - V_MIN)  # random scenario
    t = sample_t_day_given_v(int(n_eff), t0, t1, v, end_ratio=end_ratio, bias_power=bias_power)

    H = Hres_of_t_v(t, v)  # 【关键】基于工况动态算出每根水柱的真实水位
    zb, zt = (z_bed(x), z_top(x))
    z_hi = torch.max(torch.min(H, zt), zb)
    z = zb + torch.rand(n_eff, 1, device=device) * (z_hi - zb + 1e-12)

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


def loss_upstream_dry_zone_bc(model, n, t0, t1,
                              end_ratio=0.8, bias_power=1.0, w_power=2.0,
                              capillary_buffer: float = 0.5,
                              x_strip: float = 15.0):
    """上游近坡面暴露边界物理约束：只保留 x=0 毛细过渡带的边界物理。"""
    n = int(n)
    v = V_MIN + torch.rand(n, 1, device=device) * (V_MAX - V_MIN)
    t = sample_t_day_given_v(n, t0, t1, v, end_ratio=end_ratio, bias_power=bias_power)
    H = Hres_of_t_v(t, v)

    x1_fixed = torch.zeros(n, 1, device=device)
    zb1 = z_bed(x1_fixed)
    z1_lo = torch.max(H, zb1)
    z1_hi = torch.clamp(H + float(capillary_buffer), max=float(Z_TOP))
    span1 = torch.clamp(z1_hi - z1_lo, min=1e-12)
    z1 = z1_lo + torch.rand(n, 1, device=device) * span1

    x1_ = x1_fixed.detach().requires_grad_(True)
    z1_ = z1.detach().requires_grad_(True)
    t1_ = t.detach().requires_grad_(True)
    v1_ = v.detach().requires_grad_(True)

    psi1, px1, _, _ = get_grads(model, x1_, z1_, t1_, v1_, create_graph=True)
    K1 = K_from_table(psi1)
    Ks0 = float(VG.get('Ks', 1.0))
    L_noflow = ((K1 * px1) / (Ks0 + 1e-12)) ** 2
    L_pos = F.relu(psi1) ** 2
    w1 = end_weight_parametric(t1_, t0, t1, v1_, power=w_power)
    loss_layer1 = torch.mean(w1 * (L_noflow + L_pos))
    loss_layer2 = torch.tensor(0.0, device=device)
    return loss_layer1, loss_layer2

def loss_top_noflow_flux(model, n, t0, t1, end_ratio=0.8, bias_power=1.0, w_power=2.0):
    x, z, t = sample_boundary_day(n, 'top', t0, t1, end_ratio=end_ratio, bias_power=bias_power)
    v = V_MIN + torch.rand_like(x) * (V_MAX - V_MIN)  # 【新增】
    psi, px, pz, _ = get_grads(model, x, z, t, v, create_graph=True)
    K = K_from_table(psi)
    qz = -K * (pz + 1.0)
    e = qz / (K + K_EPS)
    w = end_weight_parametric(t, t0, t1, v, power=w_power)
    return torch.mean(w * e ** 2)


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


def loss_bed_noflow_flux(model, n, t0, t1, end_ratio=0.8, bias_power=1.0, w_power=2.0, *,
                         hotspot_ratio: float = BED_HOT_RATIO, hotspot_xmin: float = BED_HOT_XMIN,
                         hotspot_xmax: float = BED_HOT_XMAX, fast_v_power: float = BED_FAST_V_POWER,
                         topk_frac: float = 0.10, topk_w: float = 8.0, int_w: float = 5.0,
                         hot_w: float = 3.0, stab_w: float = BED_STAB_W,
                         anchor_ratio: float = BED_ANCHOR_RATIO):
    """Sign-aware bed flux penalty for rise cases.

    Current rise-case bed issue is no longer purely negative q_n. The dominant mode is
    early/mid-stage positive outward leakage over the middle-left bed, while a smaller
    late-time negative residue still remains near the left side. Therefore the strengthened
    terms must be truly two-sided, not only in the mean term.
    """
    x, z, t, v = sample_bed_boundary_hotspot_parametric(
        n, t0, t1, hotspot_ratio=hotspot_ratio, hotspot_xmin=hotspot_xmin, hotspot_xmax=hotspot_xmax,
        fast_v_power=fast_v_power, end_ratio=max(float(end_ratio), float(BED_END_RATIO_MIN)),
        bias_power=max(float(bias_power), float(BED_BIAS_POWER_MIN)), anchor_ratio=anchor_ratio
    )
    psi = model(x, z, t, v)
    qn = bed_outward_flux_qn(psi, x, z, bed_dzdx_fn)
    qn_nd = qn / (float(VG['Ks']) + 1e-12)

    q_neg = F.relu(-qn_nd)
    q_pos = F.relu(qn_nd)
    w = end_weight_parametric(t, t0, t1, v, power=w_power)
    w = w / (torch.mean(w) + 1e-12)
    w_sqrt = torch.sqrt(torch.clamp(w, min=0.0) + 1e-12)
    neg_w = w_sqrt * q_neg
    pos_w = w_sqrt * q_pos

    neg_coef = float(BED_NEG_W)
    pos_coef = float(BED_POS_W)

    L_mean = (
        neg_coef * torch.mean(w * q_neg ** 2)
        + pos_coef * torch.mean(w * q_pos ** 2)
        + float(stab_w) * torch.mean(w * qn_nd ** 2)
    )

    k = max(1, int(float(topk_frac) * qn_nd.numel()))
    topk_neg, _ = torch.topk(neg_w.view(-1), k=k, largest=True)
    topk_pos, _ = torch.topk(pos_w.view(-1), k=k, largest=True)
    L_topk = neg_coef * torch.mean(topk_neg ** 2) + pos_coef * torch.mean(topk_pos ** 2)

    xv = x.view(-1)
    hot_main = (xv >= float(hotspot_xmin)) & (xv <= float(hotspot_xmax))
    hot_left = (xv >= float(BED_LEFT_LATE_XMIN)) & (xv <= float(BED_LEFT_LATE_XMAX))
    hot_mask = hot_main | hot_left
    if bool(torch.any(hot_mask)):
        qn_hot = qn_nd.view(-1)[hot_mask]
        neg_hot = neg_w.view(-1)[hot_mask]
        pos_hot = pos_w.view(-1)[hot_mask]
        L_hot = (
            neg_coef * torch.mean(neg_hot ** 2)
            + pos_coef * torch.mean(pos_hot ** 2)
            + float(stab_w) * torch.mean(qn_hot ** 2)
        )
    else:
        L_hot = torch.tensor(0.0, device=device)

    idx = torch.argsort(xv)
    xs_sorted = xv[idx]
    neg_sorted = q_neg.view(-1)[idx]
    pos_sorted = q_pos.view(-1)[idx]
    Q_neg_nd = torch.trapezoid(neg_sorted, xs_sorted) / (float(DOMAIN_L) + 1e-12)
    Q_pos_nd = torch.trapezoid(pos_sorted, xs_sorted) / (float(DOMAIN_L) + 1e-12)
    L_int = neg_coef * Q_neg_nd ** 2 + pos_coef * Q_pos_nd ** 2

    return 1.0 * L_mean + float(topk_w) * L_topk + float(int_w) * L_int + float(hot_w) * L_hot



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


def sample_phreatic_points_from_cache(cache: dict, day: int, n: int, *, left_x_max: Optional[float] = 25.0,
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


def loss_data_phreatic_fixed_t(model, cache: dict, day: int, n: int, *, v_val: float, left_x_max: Optional[float] = 25.0,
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
                j_zero = int(np.argmin(np.abs(psib)))
                z_zero = float(zb[j_zero])
                z_targets = [np.clip(z_zero + dz, zmin, zmax) for dz in front_zero_offsets]
                for zt in z_targets:
                    j_local = int(np.argmin(np.abs(zb - float(zt))))
                    chosen_local.append(int(j_local))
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


def sample_field_points_from_cache(cache: dict, day: int, n: int, *, v_val: Optional[float] = None,
                                   psi_band: float = 0.5, front_ratio: float = 0.5, sat_ratio: float = 0.25,
                                   left_x_max: Optional[float] = 60.0, left_front_ratio: float = 0.25,
                                   left_strip_ratio: float = 0.25,
                                   wl_ratio: float = 0.2, wl_z_band: float = 10.0, wl_x_max: Optional[float] = 60.0,
                                   wl_only_unsat: bool = False,
                                   left_boundary_x_tol: float = 10.0, left_boundary_unsat_ratio: float = 0.15,
                                   left_boundary_z_band: float = 15.0, left_boundary_only_above_water: bool = True,
                                   left_boundary_only_unsat: bool = True,
                                   dry_ratio: float = 0.20, dry_x_max: float = 50.0,
                                   dry_z_above_min: float = 5.0, dry_z_above_max: float = 25.0,
                                   dry_only_unsat: bool = True,
                                   focus_line=None, left_exit_z: Optional[float] = None,
                                   return_indices: bool = False):
    """Sample full-field points (x,z,psi) with stratified emphasis.

    If focus_line is provided, the interface band is defined relative to the model-self-derived
    internal phreatic line rather than the external reservoir level.
    """
    if cache is None or int(day) not in cache:
        return None
    entry = cache[int(day)]
    if not (isinstance(entry, (list, tuple)) and len(entry) >= 3):
        return None
    x_np, z_np, psi_np = entry[0], entry[1], entry[2]
    if x_np is None or z_np is None or psi_np is None:
        return None
    x_np = np.asarray(x_np, dtype=np.float64).reshape(-1)
    z_np = np.asarray(z_np, dtype=np.float64).reshape(-1)
    psi_np = np.asarray(psi_np, dtype=np.float64).reshape(-1)
    N = int(min(len(x_np), len(z_np), len(psi_np)))
    if N < 4:
        return None
    x_np, z_np, psi_np = x_np[:N], z_np[:N], psi_np[:N]
    n = int(n)
    if n == 0:
        return None

    def _pack(idx_np):
        idx_np = np.asarray(idx_np, dtype=int).reshape(-1)
        x = torch.tensor(x_np[idx_np], device=device, dtype=torch.float32).view(-1, 1)
        z = torch.tensor(z_np[idx_np], device=device, dtype=torch.float32).view(-1, 1)
        psi_obs = torch.tensor(psi_np[idx_np], device=device, dtype=torch.float32).view(-1, 1)
        x = torch.clamp(x, 0.0, float(DOMAIN_L))
        zb = z_bed(x)
        zt = z_top(x)
        z = torch.max(torch.min(z, zt), zb)
        t = torch.full_like(x, float(day))
        if return_indices:
            idx_t = torch.tensor(idx_np, device=device, dtype=torch.long).view(-1, 1)
            return (x, z, t, psi_obs, idx_t)
        return (x, z, t, psi_obs)

    if n < 0 or n >= N:
        idx = np.arange(N, dtype=int)
        if idx.size > 1:
            np.random.shuffle(idx)
        return _pack(idx)

    band = float(abs(psi_band))
    front = np.where(np.abs(psi_np) <= band)[0]
    sat = np.where(psi_np > band)[0]
    unsat = np.where(psi_np < -band)[0]

    H_day = None
    if v_val is not None:
        try:
            vv = max(abs(float(v_val)), 1e-12)
            t_end = float(_DELTAH_TARGET) / vv
            H_end = float(H_START) + float(v_val) * t_end
            H_raw = float(H_START) + float(v_val) * float(day)
            lo = min(float(H_START), float(H_end))
            hi = max(float(H_START), float(H_end))
            H_day = float(min(max(H_raw, lo), hi))
        except Exception:
            H_day = None

    zphi_np = None
    if focus_line is not None:
        try:
            xk, zk = focus_line
            xk = np.asarray(xk.detach().cpu().numpy() if torch.is_tensor(xk) else xk, dtype=np.float64).reshape(-1)
            zk = np.asarray(zk.detach().cpu().numpy() if torch.is_tensor(zk) else zk, dtype=np.float64).reshape(-1)
            if xk.size >= 2 and zk.size == xk.size:
                order = np.argsort(xk)
                xk = xk[order]; zk = zk[order]
                zphi_np = np.interp(x_np, xk, zk, left=zk[0], right=zk[-1])
                if left_exit_z is None:
                    left_exit_z = float(np.interp(0.0, xk, zk, left=zk[0], right=zk[-1]))
        except Exception:
            zphi_np = None

    wlr = float(np.clip(wl_ratio, 0.0, 1.0))
    wl_band = np.empty((0,), dtype=int)
    if wlr > 0.0 and float(wl_z_band) > 0.0:
        xlim = float(DOMAIN_L if wl_x_max is None else wl_x_max)
        if zphi_np is not None:
            mask = (x_np <= xlim) & (np.abs(z_np - zphi_np) <= float(wl_z_band))
        elif H_day is not None:
            mask = (x_np <= xlim) & (np.abs(z_np - float(H_day)) <= float(wl_z_band))
        else:
            mask = np.zeros_like(x_np, dtype=bool)
        if bool(wl_only_unsat):
            mask = mask & (psi_np < -band)
        wl_band = np.where(mask)[0]

    lbx = float(max(left_boundary_x_tol, 0.0))
    lbr = float(np.clip(left_boundary_unsat_ratio, 0.0, 1.0))
    left_boundary = np.empty((0,), dtype=int)
    if lbx > 0.0 and lbr > 0.0:
        mask = (x_np <= lbx)
        if bool(left_boundary_only_unsat):
            mask = mask & (psi_np < -band)
        zref = left_exit_z if left_exit_z is not None else H_day
        if (zref is not None) and (float(left_boundary_z_band) > 0.0):
            zbnd = float(left_boundary_z_band)
            if bool(left_boundary_only_above_water):
                mask = mask & (z_np >= float(zref)) & (z_np <= float(zref) + zbnd)
            else:
                mask = mask & (np.abs(z_np - float(zref)) <= zbnd)
        left_boundary = np.where(mask)[0]

    dry_band = np.empty((0,), dtype=int)
    drr = float(np.clip(dry_ratio, 0.0, 1.0))
    if drr > 0.0 and H_day is not None and float(dry_x_max) > 0.0:
        zlo = float(H_day) + float(dry_z_above_min)
        zhi = float(H_day) + float(dry_z_above_max)
        mask = (x_np <= float(dry_x_max)) & (z_np >= zlo) & (z_np <= zhi)
        if bool(dry_only_unsat):
            mask = mask & (psi_np < -band)
        dry_band = np.where(mask)[0]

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
    if left_strip.size > 0:
        excl = []
        if wl_band.size > 0:
            excl.append(wl_band)
        if left_front.size > 0:
            excl.append(left_front)
        if left_boundary.size > 0:
            excl.append(left_boundary)
        if dry_band.size > 0:
            excl.append(dry_band)
        if len(excl) > 0:
            left_strip_pool = np.setdiff1d(left_strip, np.concatenate(excl, axis=0), assume_unique=False)

    fr = float(np.clip(front_ratio, 0.0, 1.0))
    sr = float(np.clip(sat_ratio, 0.0, 1.0))
    n_wl_band = int(round(wlr * n)) if (wlr > 0.0 and wl_band.size > 0) else 0
    n_left_boundary = int(round(lbr * n)) if (lbr > 0.0 and left_boundary.size > 0) else 0
    n_dry_band = int(round(drr * n)) if (drr > 0.0 and dry_band.size > 0) else 0
    n_left_front = int(round(lfr * n)) if lx is not None and lfr > 0.0 else 0
    n_left_strip = int(round(lsr * n)) if lx is not None and lsr > 0.0 else 0
    tot = n_wl_band + n_left_boundary + n_dry_band + n_left_front + n_left_strip
    if tot > n:
        overflow = tot - n
        dec = min(overflow, n_left_strip); n_left_strip -= dec; overflow -= dec
        if overflow > 0:
            dec = min(overflow, n_left_front); n_left_front -= dec; overflow -= dec
        if overflow > 0:
            dec = min(overflow, n_dry_band); n_dry_band -= dec; overflow -= dec
        if overflow > 0:
            dec = min(overflow, n_left_boundary); n_left_boundary -= dec; overflow -= dec
        if overflow > 0:
            n_wl_band = max(0, n_wl_band - overflow)

    n_rem = max(0, n - n_wl_band - n_left_boundary - n_dry_band - n_left_front - n_left_strip)
    n_front = int(round(fr * n_rem))
    n_sat = int(round(sr * n_rem))
    n_unsat = max(0, n_rem - n_front - n_sat)

    def _pick(idxs, k):
        if k <= 0 or idxs.size == 0:
            return np.empty((0,), dtype=int)
        return np.random.choice(idxs, size=k, replace=bool(idxs.size < k))

    idx = np.concatenate([
        _pick(wl_band, n_wl_band),
        _pick(left_boundary, n_left_boundary),
        _pick(dry_band, n_dry_band),
        _pick(left_front, n_left_front),
        _pick(left_strip_pool, n_left_strip),
        _pick(front, n_front),
        _pick(sat, n_sat),
        _pick(unsat, n_unsat)
    ], axis=0)
    if idx.size < n:
        idx = np.concatenate([idx, _pick(np.arange(N, dtype=int), n - idx.size)], axis=0)
    if idx.size > 1:
        np.random.shuffle(idx)
    idx = idx[:n]
    return _pack(idx)


def loss_data_field_fixed_t(model, cache: dict, day: int, v_val: float, n: int, *, huber_delta: float = 1.0,
                            psi_band: float = 0.5, front_ratio: float = 0.5, sat_ratio: float = 0.25,
                            left_x_max: Optional[float] = 60.0, left_front_ratio: float = 0.25,
                            left_strip_ratio: float = 0.25,
                            wl_ratio: float = 0.2, wl_z_band: float = 10.0, wl_x_max: Optional[float] = 60.0,
                            wl_only_unsat: bool = False,
                            left_boundary_x_tol: float = 10.0, left_boundary_unsat_ratio: float = 0.15,
                            left_boundary_z_band: float = 15.0, left_boundary_only_above_water: bool = True,
                            left_boundary_only_unsat: bool = True,
                            dry_ratio: float = 0.20, dry_x_max: float = 50.0,
                            dry_z_above_min: float = 5.0, dry_z_above_max: float = 25.0,
                            dry_only_unsat: bool = True,
                            hard_idx=None, hard_ratio: float = 0.0, return_details: bool = False,
                            focus_line=None, left_exit_z: Optional[float] = None):
    """Full-field snapshot loss with optional hard-example injection."""
    n = int(n)
    if n == 0:
        return None
    if n < 0:
        pack = sample_field_points_from_cache(cache, day=int(day), n=int(n), v_val=float(v_val),
            psi_band=float(psi_band), front_ratio=float(front_ratio), sat_ratio=float(sat_ratio),
            left_x_max=left_x_max, left_front_ratio=float(left_front_ratio), left_strip_ratio=float(left_strip_ratio),
            wl_ratio=float(wl_ratio), wl_z_band=float(wl_z_band), wl_x_max=wl_x_max,
            wl_only_unsat=bool(wl_only_unsat), left_boundary_x_tol=float(left_boundary_x_tol),
            left_boundary_unsat_ratio=float(left_boundary_unsat_ratio), left_boundary_z_band=float(left_boundary_z_band),
            left_boundary_only_above_water=bool(left_boundary_only_above_water),
            left_boundary_only_unsat=bool(left_boundary_only_unsat),
            dry_ratio=float(dry_ratio), dry_x_max=float(dry_x_max),
            dry_z_above_min=float(dry_z_above_min), dry_z_above_max=float(dry_z_above_max),
            dry_only_unsat=bool(dry_only_unsat), focus_line=focus_line,
            left_exit_z=left_exit_z, return_indices=bool(return_details))
        if pack is None:
            return None
        if bool(return_details):
            x, z, t, psi_obs, idx_obs = pack
        else:
            x, z, t, psi_obs = pack
            idx_obs = None
        v = torch.full_like(x, float(v_val))
        psi_pred = model(x, z, t, v)
        e = psi_pred - psi_obs
        d = float(huber_delta)
        loss = torch.mean(e ** 2) if d <= 0.0 else torch.mean(huber_per_elem(e, delta=d))
        return (loss, x, z, t, psi_obs, psi_pred, e, idx_obs) if bool(return_details) else loss

    hidx = None
    if hard_idx is not None:
        try:
            hidx = np.asarray(hard_idx, dtype=int).reshape(-1)
            hidx = hidx[np.isfinite(hidx)]
        except Exception:
            hidx = None
    n_hard = 0
    if hidx is not None and hidx.size > 0:
        hr = float(np.clip(float(hard_ratio), 0.0, 1.0))
        n_hard = int(np.clip(int(round(hr * n)), 0, n))
    n_base = int(n - n_hard)

    pack_base = None
    if n_base > 0:
        pack_base = sample_field_points_from_cache(cache, day=int(day), n=int(n_base), v_val=float(v_val),
            psi_band=float(psi_band), front_ratio=float(front_ratio), sat_ratio=float(sat_ratio),
            left_x_max=left_x_max, left_front_ratio=float(left_front_ratio), left_strip_ratio=float(left_strip_ratio),
            wl_ratio=float(wl_ratio), wl_z_band=float(wl_z_band), wl_x_max=wl_x_max,
            wl_only_unsat=bool(wl_only_unsat), left_boundary_x_tol=float(left_boundary_x_tol),
            left_boundary_unsat_ratio=float(left_boundary_unsat_ratio), left_boundary_z_band=float(left_boundary_z_band),
            left_boundary_only_above_water=bool(left_boundary_only_above_water),
            left_boundary_only_unsat=bool(left_boundary_only_unsat), focus_line=focus_line,
            left_exit_z=left_exit_z, return_indices=True)
        if pack_base is None and n_hard == 0:
            return None

    pack_hard = None
    if n_hard > 0 and (cache is not None) and (int(day) in cache):
        entry = cache[int(day)]
        if isinstance(entry, (list, tuple)) and len(entry) >= 3:
            x_np, z_np, psi_np = entry[0], entry[1], entry[2]
            x_np = np.asarray(x_np, dtype=np.float64).reshape(-1)
            z_np = np.asarray(z_np, dtype=np.float64).reshape(-1)
            psi_np = np.asarray(psi_np, dtype=np.float64).reshape(-1)
            N = int(min(len(x_np), len(z_np), len(psi_np)))
            if N > 0:
                hidx2 = hidx[(hidx >= 0) & (hidx < N)]
                if hidx2.size > 0:
                    pick = np.random.choice(hidx2, size=int(n_hard), replace=bool(hidx2.size < n_hard)).astype(int)
                    xh = torch.tensor(x_np[pick], device=device, dtype=torch.float32).view(-1, 1)
                    zh = torch.tensor(z_np[pick], device=device, dtype=torch.float32).view(-1, 1)
                    psih = torch.tensor(psi_np[pick], device=device, dtype=torch.float32).view(-1, 1)
                    xh = torch.clamp(xh, 0.0, float(DOMAIN_L))
                    zb = z_bed(xh); zt = z_top(xh)
                    zh = torch.max(torch.min(zh, zt), zb)
                    th = torch.full_like(xh, float(day))
                    ih = torch.tensor(pick, device=device, dtype=torch.long).view(-1, 1)
                    pack_hard = (xh, zh, th, psih, ih)

    if pack_base is None and pack_hard is None:
        return None
    if pack_base is None:
        x, z, t, psi_obs, idx_obs = pack_hard
    elif pack_hard is None:
        x, z, t, psi_obs, idx_obs = pack_base
    else:
        xb, zb, tb, pb, ib = pack_base
        xh, zh, th, ph, ih = pack_hard
        x = torch.cat([xb, xh], dim=0); z = torch.cat([zb, zh], dim=0)
        t = torch.cat([tb, th], dim=0); psi_obs = torch.cat([pb, ph], dim=0)
        idx_obs = torch.cat([ib, ih], dim=0)

    v = torch.full_like(x, float(v_val))
    psi_pred = model(x, z, t, v)
    e = psi_pred - psi_obs
    d = float(huber_delta)
    loss = torch.mean(e ** 2) if d <= 0.0 else torch.mean(huber_per_elem(e, delta=d))
    return (loss, x, z, t, psi_obs, psi_pred, e, idx_obs) if bool(return_details) else loss

# =====================================================================
# Self-derived phreatic focus-line cache for interface-aware sampling
# =====================================================================
_SELF_FOCUS_CACHE = None

def _curve_ema_merge(prev_curve, x_new: np.ndarray, z_new: np.ndarray, alpha: float = SELF_FOCUS_EMA):
    if prev_curve is None:
        return (x_new, z_new)
    try:
        xp, zp = prev_curve
        xp = _to_numpy_1d(xp, dtype=np.float64)
        zp = _to_numpy_1d(zp, dtype=np.float64)
        if xp.size < 2 or zp.size != xp.size:
            return (x_new, z_new)
        z_prev = np.interp(x_new, xp, zp, left=zp[0], right=zp[-1])
        z_out = float(alpha) * z_prev + (1.0 - float(alpha)) * z_new
        return (x_new, z_out)
    except Exception:
        return (x_new, z_new)


def _focus_cache_z_center(xq: torch.Tensor, tq: torch.Tensor, vq: torch.Tensor, focus_cache: dict) -> torch.Tensor:
    if focus_cache is None or str(focus_cache.get('mode', '')).lower() != 'self_cache':
        return 0.5 * (z_bed(xq) + z_top(xq))
    v_vals = torch.tensor(np.asarray(focus_cache.get('v_vals', []), dtype=np.float32), device=xq.device)
    s_vals = torch.tensor(np.asarray(focus_cache.get('s_vals', []), dtype=np.float32), device=xq.device)
    curves = focus_cache.get('curves', {})
    if v_vals.numel() == 0 or s_vals.numel() == 0 or len(curves) == 0:
        return 0.5 * (z_bed(xq) + z_top(xq))
    s = torch.clamp(tq / (Tend_of_v(vq) + 1e-12), 0.0, 1.0)
    iv = torch.argmin(torch.abs(vq - v_vals.view(1, -1)), dim=1)
    is_ = torch.argmin(torch.abs(s - s_vals.view(1, -1)), dim=1)
    zc = torch.empty_like(xq)
    pairs = torch.stack([iv, is_], dim=1)
    uniq = torch.unique(pairs, dim=0)
    for uu in uniq:
        i = int(uu[0].item())
        j = int(uu[1].item())
        key = (float(v_vals[i].item()), float(s_vals[j].item()))
        curve = curves.get(key)
        mask = (iv == i) & (is_ == j)
        if curve is None:
            zc[mask] = 0.5 * (z_bed(xq[mask]) + z_top(xq[mask]))
            continue
        xk, zk = curve
        xk = xk.view(-1).to(device=xq.device, dtype=torch.float32)
        zk = zk.view(-1).to(device=xq.device, dtype=torch.float32)
        zc[mask] = interp1d_torch(xq[mask], xk, zk)
    return zc


@torch.no_grad()
def get_self_focus_curve_exact(model, v_val: float, t_val: float, cache_dict: Optional[dict] = None,
                               ema_alpha: float = SELF_FOCUS_EMA):
    key = (round(float(v_val), 4), round(float(t_val), 4))
    prev_curve = None if cache_dict is None else cache_dict.get(key)
    x_np, z_np = phreatic_by_vertical_scan(model, float(t_val), float(v_val),
                                           nx=int(SELF_FOCUS_X_N), nz=int(SELF_FOCUS_Z_N),
                                           x_eps=0.0, psi_eps=0.001, smooth_z=5, smooth_x=5,
                                           enforce_monotone=False, enforce_x_monotone=False,
                                           continuity_pick=True, anchor_endpoints=False,
                                           psi_level=0.0, prev_curve=prev_curve)
    x_np = np.asarray(x_np, dtype=np.float64).reshape(-1)
    z_np = np.asarray(z_np, dtype=np.float64).reshape(-1)
    x_np, z_np = _curve_ema_merge(prev_curve, x_np, z_np, alpha=float(ema_alpha))
    if cache_dict is not None:
        cache_dict[key] = (x_np.copy(), z_np.copy())
    x_t = torch.tensor(x_np, device=device, dtype=torch.float32).view(-1, 1)
    z_t = torch.tensor(z_np, device=device, dtype=torch.float32).view(-1, 1)
    return (x_t, z_t)


@torch.no_grad()
def build_self_focus_cache(model, *, prev_cache=None):
    v_grid = np.linspace(float(V_MIN), float(V_MAX), int(SELF_FOCUS_V_GRID_N), dtype=np.float64)
    s_grid = np.asarray(list(SELF_FOCUS_S_GRID), dtype=np.float64)
    prev_curves = {} if prev_cache is None else prev_cache.get('curves', {})
    out = {'mode': 'self_cache', 'v_vals': v_grid.copy(), 's_vals': s_grid.copy(), 'curves': {}}
    for vv in v_grid:
        t_end = float(_DELTAH_TARGET) / max(abs(float(vv)), 1e-12)
        for ss in s_grid:
            tt = float(np.clip(float(ss) * t_end, 0.0, t_end))
            prev_curve = prev_curves.get((float(vv), float(ss)))
            x_np, z_np = phreatic_by_vertical_scan(model, tt, float(vv),
                                                   nx=int(SELF_FOCUS_X_N), nz=int(SELF_FOCUS_Z_N),
                                                   x_eps=0.0, psi_eps=0.001, smooth_z=5, smooth_x=5,
                                                   enforce_monotone=False, enforce_x_monotone=False,
                                                   continuity_pick=True, anchor_endpoints=False,
                                                   psi_level=0.0, prev_curve=prev_curve)
            x_np = np.asarray(x_np, dtype=np.float64).reshape(-1)
            z_np = np.asarray(z_np, dtype=np.float64).reshape(-1)
            x_np, z_np = _curve_ema_merge(prev_curve, x_np, z_np, alpha=float(SELF_FOCUS_EMA))
            out['curves'][(float(vv), float(ss))] = (
                torch.tensor(x_np, device=device, dtype=torch.float32).view(-1, 1),
                torch.tensor(z_np, device=device, dtype=torch.float32).view(-1, 1)
            )
    return out


def _sample_days_with_last_bias(days, k: int, *, v_val: float, force_last_day_vmin: float = 4.0,
                                force_last_day_prob: float = 1.0):
    """Sample training days with an optional bias to include the final day for fast scenarios."""
    days = [int(d) for d in days]
    if len(days) == 0:
        return []
    k = int(max(1, k))
    out = []
    if (float(v_val) >= float(force_last_day_vmin)) and (np.random.rand() < float(force_last_day_prob)):
        out.append(int(max(days)))
    if len(out) < k:
        rest = list(np.random.choice(days, size=(k - len(out)), replace=True))
        out.extend([int(d) for d in rest])
    np.random.shuffle(out)
    return out[:k]

def loss_monotone_dpsidz(model, n: int, t0: float, t1: float, *, focus_line=None, end_ratio: float = 0.8,
                         bias_power: float = 1.0):
    """单调性约束：希望 dpsi/dz <= 0，且采样与参数化主 PDE 保持一致。"""
    x, z, t, v = sample_interior_day_parametric(
        int(n), float(t0), float(t1), focus_line=focus_line,
        end_ratio=float(end_ratio), bias_power=float(bias_power),
        v=None, require_grad_v=False
    )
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


def update_rar_buffer_day(model, t0, t1, rar_buf: RARBufferDay, focus_line=None, candidates=6000, add=1500,
                          focus_ratio: Optional[float] = None, x_bias_ratio: Optional[float] = None):
    model.eval()
    with torch.enable_grad():
        x, z, t, v = sample_interior_day_parametric(candidates, t0, t1, focus_line=focus_line, end_ratio=0.0,
                                                    bias_power=1.0, v=None, require_grad_v=True,
                                                    focus_ratio=focus_ratio, x_bias_ratio=x_bias_ratio)
        res = pde_residual(model, x, z, t, v)
        score = res.abs().view(-1)
        k = min(int(add), score.numel())
        if k > 0:
            topk = torch.topk(score, k=k, largest=True).indices
            rar_buf.add(x[topk], z[topk], t[topk], v[topk], score[topk].view(-1, 1))
    model.train()



def _moving_average_np(a: np.ndarray, k: int) -> np.ndarray:
    if k <= 1:
        return a
    pad = k // 2
    ap = np.pad(a, (pad, pad), mode='edge')
    w = np.ones(k, dtype=np.float64) / k
    return np.convolve(ap, w, mode='valid')


@torch.no_grad()
def phreatic_by_vertical_scan(model, t_val, v_val: float, nx=401, nz=801, x_eps=0.5, psi_eps=0.001, smooth_z=7,
                              smooth_x=9, enforce_monotone: bool = True, enforce_x_monotone: bool = True,
                              continuity_pick: bool = True, anchor_endpoints=False, psi_level: float = 0.0,
                              prev_curve=None):
    """Unified phreatic extraction.

    Rules:
      - highest zero crossing in each x-column
      - x=0 keeps only the highest outlet point
      - minimal smoothing only; no x-monotone forcing in the main logic
    """
    model.eval()
    eps = float(abs(psi_eps))
    level = float(psi_level)
    xs = np.linspace(0.0, float(DOMAIN_L), int(nx), dtype=np.float64)
    prev_x = prev_z = None
    if prev_curve is not None and len(prev_curve) == 2 and prev_curve[0] is not None and prev_curve[1] is not None:
        prev_x = _to_numpy_1d(prev_curve[0], dtype=np.float64)
        prev_z = _to_numpy_1d(prev_curve[1], dtype=np.float64)
    zw_list = []
    prev_zw = None
    for xi in xs:
        if abs(float(xi)) <= 1e-12:
            _, z_exit, _, _ = predict_left_seepage_face_segment(model, float(t_val), float(v_val),
                                                                nz=max(200, int(nz)), psi_tol=max(0.25, eps),
                                                                use_qn=False, qn_tol=0.0)
            prev_zw = float(z_exit)
            zw_list.append(float(z_exit))
            continue
        xcol = torch.full((int(nz), 1), float(xi), device=device, dtype=torch.float32)
        zb = float(z_bed(xcol[:1]).item())
        zcol = torch.linspace(zb, float(Z_TOP), int(nz), device=device).view(-1, 1)
        tcol = torch.full_like(zcol, float(t_val))
        vcol = torch.full_like(zcol, float(v_val))
        psi = model(xcol, zcol, tcol, vcol).squeeze(1).detach().cpu().numpy()
        z_np = zcol.squeeze(1).detach().cpu().numpy()
        psi_s = _moving_average_np(psi, int(max(1, smooth_z)))
        p = psi_s - level
        crossings = []
        for i in range(1, len(p)):
            p0 = float(p[i - 1]); p1 = float(p[i]); z0 = float(z_np[i - 1]); z1 = float(z_np[i])
            if abs(p0) <= eps:
                crossings.append(z0); continue
            if abs(p1) <= eps:
                crossings.append(z1); continue
            if p0 * p1 < 0.0:
                crossings.append(float(z0 - p0 * (z1 - z0) / (p1 - p0 + 1e-12)))
        target = None
        if continuity_pick and prev_x is not None and prev_z is not None and prev_x.size >= 2:
            target = float(np.interp(float(xi), prev_x, prev_z))
        elif continuity_pick and prev_zw is not None:
            target = float(prev_zw)
        if len(crossings) == 0:
            idx0 = int(np.argmin(np.abs(p)))
            zw = float(z_np[idx0])
        elif target is not None:
            arr = np.asarray(crossings, dtype=np.float64)
            zw = float(arr[int(np.argmin(np.abs(arr - target)))])
        else:
            zw = float(np.max(crossings))
        prev_zw = zw
        zw_list.append(float(zw))
    zw_arr = np.asarray(zw_list, dtype=np.float64)
    if int(max(1, smooth_x)) > 1:
        zw_arr = _moving_average_np(zw_arr, int(max(1, smooth_x)))
    if bool(anchor_endpoints):
        zw_arr[-1] = float(H2)
    return (xs, zw_arr)



@torch.no_grad()
def find_left_exit_z_root_search(model, t_val: float, v_val: float, *, nz: int = 801, psi_level: float = 0.0,
                                 z_top_val: Optional[float] = None, max_iter: int = 30):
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
                          psi_level: float = 0.0, se_level: float = 0.99, add_left_exit_point: bool = True,
                          left_exit_psi_tol: Optional[float] = None, left_exit_use_qn: bool = False,
                          left_exit_qn_tol: float = 0.0, left_exit_guard: bool = True, left_exit_guard_tol: float = 1.0,
                          left_exit_override_z: Optional[float] = None, prev_curve=None):
    method = str(method).lower().strip()
    # If anchor_endpoints is enabled, do NOT additionally prepend a left-exit point (avoids duplicates / artificial flattening)
    add_left_exit_point = bool(add_left_exit_point) and (not bool(anchor_endpoints))
    if method in ['scan', 'psi', 'pressure']:
        x_scan, z_scan = phreatic_by_vertical_scan(model, t_val, v_val, nx=int(nx), nz=int(nz), x_eps=float(x_eps),
                                                   psi_eps=float(psi_eps), smooth_z=int(scan_smooth_z),
                                                   smooth_x=int(scan_smooth_x), enforce_monotone=True,
                                                   enforce_x_monotone=False, continuity_pick=True,
                                                   anchor_endpoints=bool(anchor_endpoints),
                                                   psi_level=float(psi_level),
                                                   prev_curve=prev_curve)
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
    if bool(anchor_endpoints):
        if x_scan.size == 0 or float(x_scan[-1]) < float(DOMAIN_L) - 1e-09:
            x_scan = np.concatenate([x_scan, np.array([float(DOMAIN_L)], dtype=np.float64)], axis=0)
            z_scan = np.concatenate([z_scan, np.array([float(H2)], dtype=np.float64)], axis=0)
    # Final cleanup: remove left-boundary vertical segment and duplicate x for stable evaluation/plotting
    x_scan, z_scan = _clean_phreatic_xy(x_scan, z_scan, left_x_tol=1e-3)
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
def eval_field_against_cache(model, field_cache, day_index: int, v_val: float, t_eval: Optional[float] = None,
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


def plot_cloud_and_phreatic(model, t_val=25.0, v_val: float = -3.0, nx=240, nz=120, method='scan', true_line=None, *,
                            true_style: str = 'both', true_stride=5, true_max_points=800, true_alpha: float = 1.0,
                            true_color: str = 'k', true_linewidth: float = 2.4, true_marker_size: int = 10,
                            pred_alpha=0.85, add_se_line: bool = False, se_level: float = 0.99,
                            add_scan_line: bool = False, psi_level: float = 0.0, add_left_seepage_face: bool = True,
                            true_seepage_face: Optional[dict] = None, left_seepage_psi_tol: Optional[float] = None,
                            save_path=None, show=True, dpi=200, prev_curve=None):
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
                                             method=method0, psi_level=float(psi_level), anchor_endpoints=True, prev_curve=prev_curve)
    xp_se = zp_se = None
    xp_scan = zp_scan = None
    x_sf = z_sf = None
    z_start_sf = z_exit_sf = None
    if bool(add_left_seepage_face):
        tol_sf = float(0.001 if left_seepage_psi_tol is None else left_seepage_psi_tol)
        z_start_sf, z_exit_sf, x_sf, z_sf = predict_left_seepage_face_segment(model, float(t_val), float(v_val), nz=801,
                                                                              psi_tol=tol_sf, use_qn=False)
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
    return (xp_main, zp_main)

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
def infer_day_from_filename(name: str) -> Optional[int]:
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


def _pick_col(df: pd.DataFrame, candidates: List[str]) -> Optional[str]:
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
            df[err_col] = err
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


def _parse_v_from_name(name: str) -> Optional[float]:
    """Parse reservoir rate v (m/d) from file/folder name.

    Supports both rising (上升, v>0) and drawdown (下降, v<0).
    Examples it can parse:
      - 库水位上升4.7md, 库水位下降3.0md
      - 上升 4.7 m/d, 下降 3.0 m/d
      - 4.7m/d, 3.0 m d
    """
    if name is None:
        return None
    s = str(name)

    # Prefer explicit Chinese keywords.
    m = re.search(r'库水位\s*(上升|下降)\s*([0-9]+(?:\.[0-9]+)?)\s*md', s)
    if m is None:
        m = re.search(r'(上升|下降)\s*([0-9]+(?:\.[0-9]+)?)\s*m', s)
    if m is not None:
        kw = m.group(1)
        mag = float(m.group(2))
        return (+abs(mag)) if (kw == '上升') else (-abs(mag))

    # Fallback: generic m/d patterns (no direction); default keep sign positive.
    m = re.search(r'([0-9]+(?:\.[0-9]+)?)\s*m\s*/\s*d', s, flags=re.IGNORECASE)
    if m is None:
        m = re.search(r'([0-9]+(?:\.[0-9]+)?)\s*m\s*d', s, flags=re.IGNORECASE)
    if m is None:
        return None
    try:
        return +abs(float(m.group(1)))
    except Exception:
        return None
def build_phreatic_cache_multi_from_folder(phreatic_root_dir: str, *, restrict_vs: Optional[List[float]] = None,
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


def auto_build_multi_v_paths(parent_dir: str,
                             dir_regex: str = r'库水位上升\s*([0-9]+(?:\.[0-9]+)?)\s*md',
                             *,
                             recursive: bool = False,
                             v_min: Optional[float] = None,
                             v_max: Optional[float] = None,
                             include_vs: Optional[List[float]] = None,
                             exclude_vs: Optional[List[float]] = None) -> Dict[float, str]:
    """Auto-scan case directories and build {v: case_dir}.
    Parse folder name by dir_regex to get |v| (positive), then return v = -|v|.
    """
    if parent_dir is None or (not os.path.isdir(parent_dir)):
        return {}
    rx = re.compile(str(dir_regex))
    patt = os.path.join(parent_dir, '**') if bool(recursive) else os.path.join(parent_dir, '*')
    dirs = [p for p in glob.glob(patt, recursive=bool(recursive)) if os.path.isdir(p)]
    out: Dict[float, str] = {}
    def _in_list(vv: float, arr: Optional[List[float]]) -> bool:
        if arr is None:
            return True
        for a in arr:
            if abs(float(vv) - float(a)) <= 1e-6:
                return True
        return False
    def _in_exclude(vv: float, arr: Optional[List[float]]) -> bool:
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
        v = +abs(float(mag))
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
                 eps: float = 1e-8, lam_min: Optional[float] = 0.2, lam_max: Optional[float] = 5.0,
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


def train_spacetime_causal(*, epochs: int = 20000, lr: float = 0.0003, lr_stage1_epoch: Optional[int] = None,
                           lr_stage2_epoch: Optional[int] = None, lr_stage1: Optional[float] = None,
                           lr_stage2: Optional[float] = None, n_pde: int = 4000, n_bc: int = 1024,
                           t_cap_start: Optional[float] = 1.0, t_cap_ramp_epochs: int = 6000, end_ratio_final: float = 0.35,
                           end_weight_power_final: float = 2.0, bias_power_start: float = 2.0,
                           pde_ramp_epochs: int = 3000, pde_min_fac: float = 0.15,
                           data_delay_epochs: int = 0, data_ramp_epochs: int = 0, data_min_fac: float = 1.0,
                           seep_delay_epochs: int = 800, seep_ramp_epochs: int = 4000,
                           seep_min_fac: float = 0.30, w_pde: float = 1.0, w_leftD: float = 20.0, w_seep: float = 15.0,
                           w_bed: float = 2.0, w_top: float = 2.0, w_data: float = 8.0, w_field: float = 15.0,
                           phreatic_days_per_v: int = 1, phreatic_single_v: Optional[float] = None,
                           phreatic_root_dir: Optional[str] = None,
                           phreatic_restrict_vs: Optional[List[float]] = None,
                           phreatic_csv_path: Optional[str] = None,
                           preloaded_phreatic_cache: Optional[dict] = None, use_data_constraint: bool = False,
                           use_field_constraint: bool = False, field_vs_per_epoch: int = 0, n_field: int = 4096, field_days_per_epoch: int = 1,
                           field_csv_path: Optional[str] = None,
                           field_xlsx_path: Optional[str] = None,
                           field_xlsx_sheet: int = 0,
                           field_excel_day_regex: str = 'day\\s*([0-9]+)',
                           field_value_is_total_head: bool = False,
                           field_value_is_kpa: bool = False,
                           field_huber_delta: float = 0.0, field_psi_band: float = 0.5, field_front_ratio: float = 0.5,
                           field_sat_ratio: float = 0.25,
                           field_left_x_max: Optional[float] = 60.0,
                           field_left_front_ratio: float = 0.25, field_left_strip_ratio: float = 0.25,
                           field_wl_ratio: float = 0.2, field_wl_z_band: float = 10.0,
                           field_wl_x_max: Optional[float] = 60.0, field_wl_only_unsat: bool = False,
                           field_left_boundary_x_tol: float = 10.0, field_left_boundary_unsat_ratio: float = 0.15,
                           field_left_boundary_z_band: float = 15.0, field_left_boundary_only_above_water: bool = True,
                           field_left_boundary_only_unsat: bool = True,
                           field_dry_ratio: float = 0.20, field_dry_x_max: float = 50.0,
                           field_dry_z_above_min: float = 5.0, field_dry_z_above_max: float = 25.0,
                           field_dry_only_unsat: bool = True,
                           phreatic_vs_per_epoch: int = 1,
                           use_rar: bool = True, rar_update_every: int = 250,
                           rar_warmup_epochs: int = 800, rar_candidates: int = 8000, rar_add: int = 1000,
                           rar_ratio_max: float = 0.2, rar_freeze_epoch: Optional[int] = None,
                           ckpt_dir: str = 'checkpoints_route1', best_eval_every: int = 300, val_mode: str = 'field',
                           val_days: Optional[List[int]] = None,
                           val_progress_fracs: Optional[Union[Tuple[float, ...], List[float]]] = (0.1, 0.5, 0.9),
                           val_progress_weights: Optional[Union[Tuple[float, ...], List[float]]] = None,
                           val_use_all_days: bool = False,
                           val_late_weight_power: float = 2.0,
                           val_late_weight_gain: float = 1.0,
                           val_equal_weight_by_v: bool = True,
                           front_x_max: Optional[float] = None,
                           relobralo_alpha: float = 0.999,
                           relobralo_rho: float = 0.999, relobralo_tau: float = 1.0, relobralo_eps: float = 1e-8,
                           relobralo_warmup: int = 3750, relobralo_print_every: int = 100,
                           use_relobralo: bool = True,
                           # Rise-specific bed controls: middle hotspot + sign-aware flux penalty
                           bed_hotspot_ratio: float = BED_HOT_RATIO,
                           bed_hotspot_xmin: float = BED_HOT_XMIN,
                           bed_hotspot_xmax: float = BED_HOT_XMAX,
                           bed_fast_v_power: float = BED_FAST_V_POWER,
                           bed_anchor_ratio: float = BED_ANCHOR_RATIO,
                           bed_out_topk_frac: float = 0.10,
                           bed_out_topk_w: float = 8.0,
                           bed_out_int_w: float = 5.0,
                           bed_out_hot_w: float = 3.0,
                           bed_out_stab_w: float = BED_STAB_W,

                           preloaded_field_cache: dict = None,
                           preloaded_val_field_cache: dict = None,
                           preloaded_val_phreatic_cache: dict = None):
    # ------------------ 新增的拦截代码 ------------------
    field_cache = None
    val_field_cache = None
    val_phreatic_cache = None
    if preloaded_field_cache is not None:
        field_cache = preloaded_field_cache
        print(f"[INFO] 成功接收多工况数据字典！共计 {len(field_cache)} 个训练工况。")
    if preloaded_val_field_cache is not None:
        val_field_cache = preloaded_val_field_cache
        print(f"[INFO] 成功接收验证场数据字典！共计 {len(val_field_cache)} 个验证工况。")
    if preloaded_val_phreatic_cache is not None:
        val_phreatic_cache = preloaded_val_phreatic_cache
        try:
            vlist_val = sorted([float(k) for k in val_phreatic_cache.keys()])
        except Exception:
            vlist_val = []
        print(f'[INFO] Use preloaded validation phreatic_cache. Vs={vlist_val} (V={len(vlist_val)})')
    # ----------------------------------------------------
    epochs = int(epochs)
    n_pde = int(n_pde)
    n_bc = int(n_bc)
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
            try:
                vlist = sorted([float(k) for k in phreatic_cache.keys()])
            except Exception:
                vlist = []
            print(f'[INFO] Use preloaded phreatic_cache. Vs={vlist} (V={len(vlist)})')
        elif phreatic_root_dir is not None:
            try:
                phreatic_cache = build_phreatic_cache_multi_from_folder(phreatic_root_dir,
                                                                        restrict_vs=phreatic_restrict_vs, verbose=True)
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
    model = PINN_SpaceTime(width=128, depth=6, t0=0.0, t1=float(T_MAX), g_mode='exp', g_tau=1.0,
                           zero_init_last=True).to(device)
    model.train()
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
    relobralo_m = 5
    relobralo = ReLoBRaLo(relobralo_m, alpha=float(relobralo_alpha), rho_prob=float(relobralo_rho), tau=float(relobralo_tau),
                          eps=float(relobralo_eps), lam_min=0.2, lam_max=5.0, device=device, dtype=torch.float32) if bool(use_relobralo) else None

    # ------------------ Field hard-mining pool (band topK indices per (v,day)) ------------------


    def _default_val_days():
        ds = []
        if val_days is not None:
            return [int(d) for d in val_days]
        eval_field_cache = val_field_cache if val_field_cache is not None else field_cache
        eval_ph_cache = val_phreatic_cache if val_phreatic_cache is not None else phreatic_cache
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
        elif val_mode.lower().strip() == 'phreatic' and eval_ph_cache is not None:
            ds = sorted([d for d in eval_ph_cache.keys() if 0 <= int(d) <= int(math.floor(float(T_MAX)))])
        else:
            ds = [0, int(round(float(T_MAX)))]
        if len(ds) == 0:
            ds = [0, int(round(float(T_MAX)))]
        if (not bool(val_use_all_days)) and len(ds) > 6:
            mid = ds[len(ds) // 2]
            ds = [ds[0], mid, ds[-1]]
        return ds

    def _relative_eval_days_for_v(v_key, v_cache):
        if v_cache is None or len(v_cache) == 0:
            return []
        avail = sorted([int(d) for d in v_cache.keys() if 0 <= int(d) <= int(math.floor(float(T_MAX)))])
        if len(avail) == 0:
            return []
        if bool(val_use_all_days) and val_days is None:
            return [int(d) for d in avail]
        if val_progress_fracs is None or val_days is not None:
            return [int(d) for d in val_days_use if int(d) in set(avail)]
        try:
            v_abs = abs(float(v_key))
        except Exception:
            v_abs = abs(float(V_MIN))
        t_end = min(float(T_MAX), float(float(_DELTAH_TARGET) / max(v_abs, 1e-12)))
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

    def _val_day_weights_for_v(v_key, days_v):
        if days_v is None or len(days_v) == 0:
            return np.zeros((0,), dtype=np.float64)
        days_v = [int(d) for d in days_v]
        if not bool(val_use_all_days):
            if val_progress_weights is not None and val_progress_fracs is not None and len(val_progress_weights) == len(days_v):
                w = np.asarray([float(x) for x in val_progress_weights], dtype=np.float64)
                return np.maximum(w, 1e-12)
            return np.ones((len(days_v),), dtype=np.float64)
        try:
            v_abs = abs(float(v_key))
        except Exception:
            v_abs = abs(float(V_MIN))
        t_end = min(float(T_MAX), float(float(_DELTAH_TARGET) / max(v_abs, 1e-12)))
        t_end = max(float(t_end), 1.0)
        s = np.clip(np.asarray(days_v, dtype=np.float64) / float(t_end), 0.0, 1.0)
        w = 1.0 + float(val_late_weight_gain) * np.power(s, float(val_late_weight_power))
        return np.maximum(w, 1e-12)

    def _val_days_desc():
        if val_mode.lower().strip() == 'field' and val_days is None and bool(val_use_all_days):
            return f'all_days(weighted_late,power={float(val_late_weight_power):g},gain={float(val_late_weight_gain):g})'
        if val_mode.lower().strip() == 'field' and val_days is None and val_progress_fracs is not None:
            fr = [float(f) for f in val_progress_fracs]
            return f'relative_fracs={fr}'
        return f'days={val_days_use}'

    val_days_use = _default_val_days()
    print(f'[INFO] Validation mode={val_mode}, {_val_days_desc()}')
    if val_mode.lower().strip() == 'field' and (val_field_cache if val_field_cache is not None else field_cache) is not None and val_days is None and (val_progress_fracs is not None or bool(val_use_all_days)):
        eval_field_cache = val_field_cache if val_field_cache is not None else field_cache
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
        focus_ratio = float(PDE_FOCUS_RATIO_EARLY + (PDE_FOCUS_RATIO_LATE - PDE_FOCUS_RATIO_EARLY) * p)
        x_bias_ratio = float(PDE_X_BIAS_RATIO_EARLY + (PDE_X_BIAS_RATIO_LATE - PDE_X_BIAS_RATIO_EARLY) * p)
        field_hard_ratio = float(FIELD_HARD_RATIO_MAX * p)
        return (float(t_cap), float(end_ratio), float(bias_p), float(w_power), float(focus_ratio), float(x_bias_ratio), float(field_hard_ratio))


    def _ramp(ep_, ramp_epochs):
        if ramp_epochs is None or int(ramp_epochs) <= 0:
            return 1.0
        return float(np.clip(ep_ / (float(ramp_epochs) + 1e-12), 0.0, 1.0))

    def pde_fac(ep_):
        minf = float(np.clip(pde_min_fac, 0.0, 1.0))
        s = _ramp(ep_, pde_ramp_epochs)
        return minf + (1.0 - minf) * s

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
            base = 1.0
        else:
            s = float(np.clip((ep_ - start) / (float(ramp) + 1e-12), 0.0, 1.0))
            base = minf + (1.0 - minf) * s

        pre_full_cap = float(np.clip(DATA_FAC_PRE_FULL_CAP, 0.0, 1.0))
        if ep_ < int(t_cap_ramp_epochs):
            return min(base, pre_full_cap)

        post_ramp = int(max(1, ramp))
        s_post = float(np.clip((ep_ - int(t_cap_ramp_epochs)) / (float(post_ramp) + 1e-12), 0.0, 1.0))
        post_full = pre_full_cap + (1.0 - pre_full_cap) * s_post
        return float(np.clip(max(base if base < pre_full_cap else 0.0, post_full), 0.0, 1.0))

    best_score = float('inf')
    best_state = None
    best_epoch = -1
    best_metrics = None
    best_path = os.path.join(ckpt_dir, 'best_route1.pt') if ckpt_dir is not None else None

    @torch.no_grad()
    def evaluate(ep_):
        nonlocal best_score, best_state, best_epoch, best_metrics
        mode = val_mode.lower().strip()
        eval_field_cache = val_field_cache if val_field_cache is not None else field_cache
        eval_ph_cache = val_phreatic_cache if val_phreatic_cache is not None else phreatic_cache
        if mode == 'field' and eval_field_cache is not None:
            maes = []
            mae_weights = []
            details = {}
            is_multi_v = (len(eval_field_cache) > 0 and isinstance(next(iter(eval_field_cache.values())), dict))
            if is_multi_v:
                v_scores = []
                day_spec = {}
                day_weights_spec = {}
                for v_key, v_cache in eval_field_cache.items():
                    days_v = _relative_eval_days_for_v(v_key, v_cache)
                    day_spec[f'v={float(v_key):g}'] = [int(d) for d in days_v]
                    day_weights = _val_day_weights_for_v(v_key, days_v)
                    day_weights_spec[f'v={float(v_key):g}'] = [float(x) for x in day_weights.tolist()]
                    maes_v = []
                    weights_v = []
                    for idx_d, d in enumerate(days_v):
                        dd = int(d)
                        if dd not in v_cache:
                            continue
                        m = eval_field_against_cache(model, v_cache, day_index=dd, v_val=float(v_key), t_eval=float(dd),
                                                     batch_size=16384)
                        if m is None:
                            continue
                        mae_i = float(m['mae'])
                        w_i = float(day_weights[idx_d]) if idx_d < len(day_weights) else 1.0
                        maes_v.append(mae_i)
                        weights_v.append(w_i)
                        maes.append(mae_i)
                        mae_weights.append(w_i)
                        details[f'v={float(v_key):g}|day={dd}'] = dict(m, eval_weight=float(w_i))
                    if len(maes_v) > 0:
                        if len(weights_v) == len(maes_v) and float(np.sum(weights_v)) > 0.0:
                            v_scores.append(float(np.average(maes_v, weights=weights_v)))
                        else:
                            v_scores.append(float(np.mean(maes_v)))
                if len(maes) == 0:
                    return None
                if bool(val_equal_weight_by_v) and len(v_scores) > 0:
                    score = float(np.mean(v_scores))
                else:
                    if len(mae_weights) == len(maes) and float(np.sum(mae_weights)) > 0.0:
                        score = float(np.average(maes, weights=mae_weights))
                    else:
                        score = float(np.mean(maes))
                metrics = {'score': score, 'mode': 'field', 'days': day_spec, 'day_weights': day_weights_spec, 'details': details,
                           'val_equal_weight_by_v': bool(val_equal_weight_by_v), 'val_use_all_days': bool(val_use_all_days)}
            else:
                v_single = float(V_MIN)
                eval_days = _relative_eval_days_for_v(v_single, eval_field_cache)
                day_weights = _val_day_weights_for_v(v_single, eval_days)
                for idx_d, d in enumerate(eval_days):
                    dd = int(d)
                    m = eval_field_against_cache(model, eval_field_cache, day_index=dd, v_val=v_single, t_eval=float(dd),
                                                 batch_size=16384)
                    if m is None:
                        continue
                    maes.append(float(m['mae']))
                    mae_weights.append(float(day_weights[idx_d]) if idx_d < len(day_weights) else 1.0)
                    details[int(dd)] = dict(m, eval_weight=float(day_weights[idx_d]) if idx_d < len(day_weights) else 1.0)
                if len(maes) == 0:
                    return None
                if len(mae_weights) == len(maes) and float(np.sum(mae_weights)) > 0.0:
                    score = float(np.average(maes, weights=mae_weights))
                else:
                    score = float(np.mean(maes))
                metrics = {'score': score, 'mode': 'field', 'days': [int(d) for d in eval_days],
                           'day_weights': [float(x) for x in day_weights.tolist()], 'details': details,
                           'val_use_all_days': bool(val_use_all_days)}
        elif mode == 'phreatic' and eval_ph_cache is not None:
            maes = []
            details = {}
            for d in val_days_use:
                m = eval_phreatic_against_cache(model, day_index=int(d), t_eval=float(d), device_unused=None,
                                                ph_cache=eval_ph_cache, v_val=float(V_MIN), n_x=201, n_z=401,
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
        t_cap_eval, _, _, _, _, _, _ = time_curriculum(int(ep_))
        allow_best_update = (float(t_cap_eval) >= float(T_MAX) * float(BEST_UPDATE_MIN_TCAP_FRAC))
        if allow_best_update and (score + 1e-12 < best_score):
            best_score = float(score)
            best_epoch = int(ep_)
            best_metrics = metrics
            best_state = copy.deepcopy(model.state_dict())
            if best_path is not None:
                torch.save(
                    {'epoch': best_epoch, 'score': best_score, 'model_state': best_state, 'metrics': best_metrics},
                    best_path)
            print(f"[BEST] Ep{ep_:6d} score={best_score:.4e} mode={metrics['mode']} saved={best_path}")
        else:
            tag = '[EVAL]' if allow_best_update else '[EVAL-HOLD]'
            print(
                f"{tag} Ep{ep_:6d} score={float(score):.4e} (best={best_score:.4e} @Ep{best_epoch}) t_cap={float(t_cap_eval):.2f}")
        return metrics

    # ---- A/C) Training-phase state ----
    full_time_epoch = None  # first epoch when t_cap reaches T_MAX (or very close)
    BEST_UPDATE_MIN_TCAP_FRAC = 0.98  # only update BEST when t_cap >= frac*T_MAX
    SEEPFACE_DIR_RAMP_EPOCHS = 2000  # C) ramp seepage-face Dirichlet weight after full-time is reached
    self_focus_cache = None
    self_focus_curve_day_cache = {}
    field_hard_pool = {}

    for ep in range(1, epochs + 1):
        opt.zero_grad(set_to_none=True)
        t_cap, end_ratio, bias_p, w_power, focus_ratio_cur, x_bias_ratio_cur, field_hard_ratio_cur = time_curriculum(ep)
        # Training no longer chases the model self-derived phreatic line.
        self_focus_cache = None
        # ---- B) Day sampling cap follows current t_cap (avoid using future-day data) ----
        if full_time_epoch is None and float(t_cap) >= float(T_MAX) - 1e-6:
            full_time_epoch = int(ep)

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
                                     end_ratio=end_ratio, bias_power=bias_p, w_power=w_power, return_both=True,
                                     focus_ratio=focus_ratio_cur, x_bias_ratio=x_bias_ratio_cur)
        lsub = loss_left_submerged_dirichlet(model, n_bc, t0, t1, end_ratio=end_ratio, bias_power=bias_p,
                                             w_power=w_power)
        _l1, _l2 = loss_upstream_dry_zone_bc(
            model, n_bc, t0, t1,
            end_ratio=end_ratio, bias_power=bias_p,
            w_power=w_power, capillary_buffer=0.5,
            x_strip=15.0)
        lseep   = _l1   # 毛细过渡带（Neumann 零通量）
        lanchor = _l2   # 干燥未湿润段（时变 Dirichlet）
        lbed = loss_bed_noflow_flux(
            model, n_bc, t0, t1,
            end_ratio=end_ratio, bias_power=bias_p, w_power=w_power,
            hotspot_ratio=bed_hotspot_ratio,
            hotspot_xmin=bed_hotspot_xmin,
            hotspot_xmax=bed_hotspot_xmax,
            fast_v_power=bed_fast_v_power,
            anchor_ratio=bed_anchor_ratio,
            topk_frac=bed_out_topk_frac,
            topk_w=bed_out_topk_w,
            int_w=bed_out_int_w,
            hot_w=bed_out_hot_w,
            stab_w=bed_out_stab_w,
        )
        ltop = loss_top_noflow_flux(model, n_bc, t0, t1, end_ratio=end_ratio, bias_power=bias_p, w_power=w_power)
        ldata = 0.0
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
                    chosen_days = _sample_days_with_last_bias(
                        day_keys, kd, v_val=float(vv),
                        force_last_day_vmin=4.0,
                        force_last_day_prob=1.0
                    )
                    for d in chosen_days:
                        pairs.append((float(vv), int(d)))
                        li = loss_data_phreatic_fixed_t(model, phreatic_cache[vv], day=int(d), n=1024,
                                                        v_val=float(vv), left_x_max=30.0,
                                                        left_ratio=0.6,
                                                        force_front_k=8)
                        if li is not None:
                            acc.append(li)
                if len(acc) > 0:
                    ldata = torch.mean(torch.stack(acc))
                # ------------------ Field snapshots (multi-v) + hard mining + band loss ------------------
        lfield = torch.tensor(0.0, device=device)
        if use_field_constraint and field_cache is not None and (float(w_field) > 0.0):
            v_keys = list(field_cache.keys())
            if len(v_keys) > 0:
                acc = []
                acc_band = []
                acc_band_max = []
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
                    # only use days within current curriculum window
                    days = [int(dd) for dd in days if int(dd) <= int(day_cap)]
                    if len(days) == 0:
                        continue

                    k = int(max(1, field_days_per_epoch))
                    chosen_days = list(np.random.choice(days, size=k, replace=True))

                    for d in chosen_days:
                        key = (float(v_val), int(d))
                        # ---- hard mining update: band full/large candidates -> topK by |err| ----

                        focus_day = None
                        left_exit_z_day = None
                        ret = loss_data_field_fixed_t(
                            model, v_cache, day=int(d), v_val=float(v_val), n=int(n_field),
                            huber_delta=float(field_huber_delta),
                            psi_band=float(field_psi_band),
                            front_ratio=float(field_front_ratio),
                            sat_ratio=float(field_sat_ratio),
                            left_x_max=field_left_x_max,
                            left_front_ratio=float(field_left_front_ratio),
                            left_strip_ratio=float(field_left_strip_ratio),
                            wl_ratio=float(field_wl_ratio), wl_z_band=float(field_wl_z_band), wl_x_max=field_wl_x_max,
                            wl_only_unsat=bool(field_wl_only_unsat),
                            left_boundary_x_tol=float(field_left_boundary_x_tol),
                            left_boundary_unsat_ratio=float(field_left_boundary_unsat_ratio),
                            left_boundary_z_band=float(field_left_boundary_z_band),
                            left_boundary_only_above_water=bool(field_left_boundary_only_above_water),
                            left_boundary_only_unsat=bool(field_left_boundary_only_unsat),
                            dry_ratio=float(field_dry_ratio), dry_x_max=float(field_dry_x_max),
                            dry_z_above_min=float(field_dry_z_above_min), dry_z_above_max=float(field_dry_z_above_max),
                            dry_only_unsat=bool(field_dry_only_unsat),
                            hard_idx=field_hard_pool.get(key, None), hard_ratio=float(field_hard_ratio_cur),
                            return_details=True, focus_line=focus_day, left_exit_z=left_exit_z_day
                        )
                        if ret is None:
                            continue
                        li, x_f, z_f, t_f, psi_obs_f, psi_pred_f, e_f, idx_f = ret
                        acc.append(li)
                        if idx_f is not None and idx_f.numel() > 0:
                            idx_np = idx_f.detach().view(-1).cpu().numpy().astype(int)
                            err_np = e_f.detach().abs().view(-1).cpu().numpy()
                            k_add = int(min(FIELD_HARD_TOPK_ADD, idx_np.size))
                            if k_add > 0:
                                top_local = np.argsort(err_np)[-k_add:]
                                new_idx = idx_np[top_local]
                                old_idx = field_hard_pool.get(key, np.empty((0,), dtype=int))
                                merged = np.unique(np.concatenate([old_idx, new_idx], axis=0))
                                if merged.size > int(FIELD_HARD_POOL_MAX):
                                    merged = merged[-int(FIELD_HARD_POOL_MAX):]
                                field_hard_pool[key] = merged

                if len(acc) > 0:
                    lfield = torch.mean(torch.stack(acc))
                if len(acc_band) > 0:
                    lband = torch.mean(torch.stack(acc_band))
                if len(acc_band_max) > 0:
                    band_max = torch.max(torch.stack(acc_band_max))
        fac_pde = float(pde_fac(ep))
        fac_seep = float(seep_fac(ep))
        fac_data = float(data_fac(ep))

        # ------------------ Objective (fixed weights) ------------------
        L_data = fac_data * (float(w_data) * ldata + float(w_field) * lfield)

        L_pde = float(w_pde) * fac_pde * lpde
        L_left = float(w_leftD) * lsub
        L_top = float(w_top) * ltop
        L_bed = float(w_bed) * lbed
        L_bc_other = L_left + L_top
        L_seep = fac_seep * float(w_seep) * lseep

        group_entries = [
            ('pde', L_pde, True),
            ('bc_other', L_bc_other, True),
            ('bed', L_bed, True),
            ('seep', L_seep, True),
            ('data', L_data, True),
        ]
        groups = [v for _, v, active in group_entries if active]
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
        loss.backward()
        opt.step()
        if use_rar and rar_buf is not None and (ep % int(rar_update_every) == 0) and (ep > int(rar_warmup_epochs)):
            if rar_freeze_epoch is None or ep < int(rar_freeze_epoch):
                update_rar_buffer_day(model, t0, t1, rar_buf, focus_line=None, candidates=int(rar_candidates),
                                      add=int(rar_add), focus_ratio=focus_ratio_cur, x_bias_ratio=x_bias_ratio_cur)
        if ep == 1 or ep % 50 == 0:
            with torch.no_grad():
                errR = monitor_right_bc_mean_abs(model, n=512, t_eval=float(min(t1, float(T_MAX))))
            print(
                f"Ep{ep:6d}/{epochs} t_cap={t1:.3f} end_ratio={end_ratio:.2f} bias_p={bias_p:.2f} "
                f"fac(pde)={fac_pde:.2f} fac(seep)={fac_seep:.2f} fac(data)={fac_data:.2f} "
                f"lr={float(opt.param_groups[0].get('lr', lr0)):.1e} "
                f"Loss={float(loss.detach().item()):.3e} "
                f"PDE(x{int(PDE_SCALE)})={float(lpde.detach().item()):.3e} "
                f"PDEraw={float(lpde_raw.detach().item()):.3e} "
                f"Lsub={float(lsub.detach().item()):.3e} "
                f"Lseep={float(lseep.detach().item()):.3e} "
                f"Lanchor={float(lanchor.detach().item()):.3e} "
                f"Bed={float(lbed.detach().item()):.3e} "
                f"Data={(float(ldata.detach().item()) if isinstance(ldata, torch.Tensor) else float(ldata)):.3e} "
                f"Field={(float(lfield.detach().item()) if isinstance(lfield, torch.Tensor) else float(lfield)):.3e} "
                f"RARbuf={(len(rar_buf) if rar_buf is not None else 0)}"
                f"{(' RLB=' + str([round(float(x),3) for x in lam.detach().cpu().tolist()])) if lam is not None and ep % int(relobralo_print_every) == 0 else ''}"
            )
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
    V_PRED = 4.7

    # ===================== 训练集工况（有数据） =====================
    # 方式A（小数据量）：手动列出训练工况：键为下降速率 v (m/d)，值为该速率下每天 Excel 的文件夹路径
    manual_multi_v_paths = {
        -5.0: r"G:\Software\Pycharm\Project1\PINN\联合工况训练\库水位下降5.0md",
        -3.0: r"G:\Software\Pycharm\Project1\PINN\联合工况训练\库水位下降3.0md",
        -2.0: r"G:\Software\Pycharm\Project1\PINN\联合工况训练\库水位下降2.0md",
    }

    # 方式B（推荐用于 2.0~5.0、0.1 步长的大批量工况）：自动扫描训练根目录下的子文件夹
    # 你只需要把工况文件夹按类似“库水位下降2.1md/Day*.xlsx”放到 TRAIN_CASES_ROOT 下即可自动加入训练。
    AUTO_SCAN_TRAIN_CASES = True
    TRAIN_CASES_ROOT = r"G:\Software\Pycharm\Project1\3.24上升\修改VG函数\训练数据\压力水头数据"
    TRAIN_CASE_DIR_REGEX = r"库水位上升\s*([0-9]+(?:\.[0-9]+)?)\s*md"
    TRAIN_INCLUDE_VS = [1.0, 2.0, 3.0]  # 只保留训练工况 1.0 / 2.0 / 3.0 m/d
    TRAIN_EXCLUDE_VS = [float(V_PRED)]  # 防止把预测工况混入训练（数据泄漏）
    VAL_INCLUDE_VS = [1.5, 2.5]  # 验证集单独使用 1.5 / 2.5 m/d（不参与训练）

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

    if float(V_PRED) in [float(k) for k in multi_v_paths.keys()]:
        raise ValueError(f'V_PRED={V_PRED} 出现在训练集 multi_v_paths 里了，这会把预测变成插值/记忆。请移除该工况数据。')

    # ===================== (可选) 训练阶段：浸润线数据约束（多工况，从一个文件夹读取） =====================
    # 把所有训练工况的浸润线 csv/xlsx 放到同一个文件夹（可递归子目录）。
    # 文件名或父文件夹名需要包含类似 “库水位下降2.5md” 的字段，才能解析出 v=-2.5。
    # 为避免“预测工况”混入训练，这里训练时会强制 restrict_vs=multi_v_paths.keys()。
    USE_PHREATIC_CONSTRAINT = True  # <<< 需要开启就改 True
    PHREATIC_ROOT_DIR = r"G:\Software\Pycharm\Project1\3.24上升\修改VG函数\训练数据\浸润线数据"# <<< 例如 r"G:\Software\Pycharm\Project1\PINN\phreatic_folder"

    # ===================== 稀疏训练数据配置（采样桶加密） =====================
    # 修改说明：
    # 1) FIELD_X_TARGETS：在 x=1~5m 增加更密的采样点，专门覆盖
    #    左侧近边界浸润锋推进带（原误差集中区 x=2~20m）
    # 2) FIELD_Z_FRACS：增加高区分数，覆盖 z > H(t) 的干燥带
    #    （原来只有 0.75/0.9 两个高区点，现在增加到 6 个）
    FIELD_X_TARGETS = (1.0, 2.0, 3.0, 5.0, 8.0, 12.0, 16.0,
                       20.0, 30.0, 40.0, 60.0, 100.0, 200.0, 300.0, 380.0)
    FIELD_X_TOL = 3.0
    FIELD_Z_FRACS = (0.15, 0.35, 0.55, 0.70, 0.80, 0.88, 0.93, 0.97)
    SPARSE_DAY_FRACS = (0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95)
    SPARSE_POINTS = True
    SPARSE_TRAIN_DAYS = True

    def _select_sparse_days(cache_v: dict, v_val: float, day_fracs=SPARSE_DAY_FRACS) -> dict:
        if cache_v is None or len(cache_v) == 0:
            return cache_v
        all_days = sorted(int(d) for d in cache_v.keys())
        if len(all_days) <= len(day_fracs):
            return cache_v
        t_end = max(all_days)
        selected = set()
        for frac in day_fracs:
            target = int(round(float(frac) * float(t_end)))
            best = min(all_days, key=lambda d: abs(int(d) - int(target)))
            selected.add(int(best))
        if 0 in cache_v:
            selected.add(0)
        out = {int(d): cache_v[int(d)] for d in sorted(selected) if int(d) in cache_v}
        print(f"    [SPARSE] v={float(v_val):g}: {len(all_days)}天 → {len(out)}天, 选中={sorted(out.keys())}")
        return out

    def _build_cache_from_paths(v_paths: Dict[float, str], sparse_monitor: bool = False, sparse_days: bool = False):
        out = {}
        max_day = 0
        for v_val, path in v_paths.items():
            if not os.path.exists(path):
                print(f"[WARN] 找不到路径，跳过此工况: {path}")
                continue
            tag = '验证' if (not sparse_monitor and not sparse_days) else '训练'
            print(f"========== 正在加载{tag}工况 v = {float(v_val)} m/d 的压力水头数据 ==========")
            cache_v = build_field_cache_from_excels(
                path, sheet_name=0, filename_day_regex=r'day\s*([0-9]+)',
                value_is_total_head=False, value_is_kpa=False, validate_total_head=True
            )
            t_end_cap = int(math.floor(float(_DELTAH_TARGET) / max(1e-12, abs(float(v_val)))))
            if cache_v:
                cache_v = {int(d): cache_v[int(d)] for d in cache_v.keys() if int(d) <= t_end_cap}
            if sparse_days and cache_v:
                cache_v = _select_sparse_days(cache_v, v_val)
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

    # ===================== 构建验证集缓存（与训练分离，全量） =====================
    val_multi_v_paths = auto_build_multi_v_paths(
        TRAIN_CASES_ROOT, TRAIN_CASE_DIR_REGEX, recursive=False,
        v_min=float(V_MIN), v_max=float(V_MAX),
        include_vs=VAL_INCLUDE_VS, exclude_vs=TRAIN_INCLUDE_VS + [float(V_PRED)]
    )
    if len(val_multi_v_paths) == 0:
        print(f"[WARN] 未扫描到验证工况 Vs={VAL_INCLUDE_VS}，验证将回退到训练缓存。")
    else:
        print(f"[INFO] Validation cases: V={len(val_multi_v_paths)} Vs={sorted(list(val_multi_v_paths.keys()))}")

    print("\n===== 验证集（全量数据）=====")
    preloaded_val_cache, val_max_day = _build_cache_from_paths(val_multi_v_paths, sparse_monitor=False, sparse_days=False)

    preloaded_val_phreatic_cache = None
    if bool(USE_PHREATIC_CONSTRAINT):
        try:
            preloaded_val_phreatic_cache = build_phreatic_cache_multi_from_folder(
                PHREATIC_ROOT_DIR, restrict_vs=VAL_INCLUDE_VS, verbose=True
            )
            if preloaded_val_phreatic_cache is not None and len(preloaded_val_phreatic_cache) == 0:
                preloaded_val_phreatic_cache = None
        except Exception as e:
            print(f"[WARN] 构建验证浸润线缓存失败: {e}.")
            preloaded_val_phreatic_cache = None

    # ===================== 构建训练集缓存（稀疏时间 + 稀疏监测点） =====================
    print("\n===== 训练集（稀疏采样）=====")
    preloaded_cache, train_max_day = _build_cache_from_paths(multi_v_paths, sparse_monitor=SPARSE_POINTS, sparse_days=SPARSE_TRAIN_DAYS)

    # 训练时统一使用 train/val union 的最大整数天作为全局时间窗口
    global_max_day = max(int(train_max_day), int(val_max_day), int(math.ceil(float(_DELTAH_TARGET) / max(1e-12, float(V_MIN)))))
    T_MAX = float(global_max_day)
    print(f"\n[INFO] 自动推断训练集最大时间窗口 T_MAX = {T_MAX} 天\n")

    preloaded_train_phreatic_cache = None
    if bool(USE_PHREATIC_CONSTRAINT):
        try:
            tmp_train_ph = build_phreatic_cache_multi_from_folder(
                PHREATIC_ROOT_DIR, restrict_vs=list(multi_v_paths.keys()), verbose=True
            )
            if tmp_train_ph is not None and len(tmp_train_ph) > 0:
                preloaded_train_phreatic_cache = {}
                for _vv, _vcache in tmp_train_ph.items():
                    _vc = {int(d): _vcache[int(d)] for d in _vcache.keys() if int(d) <= int(math.floor(float(_DELTAH_TARGET) / max(1e-12, abs(float(_vv)))))}
                    if SPARSE_TRAIN_DAYS and _vc:
                        _vc = _select_sparse_days(_vc, float(_vv))
                    preloaded_train_phreatic_cache[float(_vv)] = _vc
                tot_days = int(sum(len(v) for v in preloaded_train_phreatic_cache.values()))
                print(f"[INFO] 浸润线稀疏采样完成: {len(preloaded_train_phreatic_cache)}个工况, 共{tot_days}天")
            else:
                preloaded_train_phreatic_cache = None
        except Exception as e:
            print(f"[WARN] 构建训练浸润线稀疏缓存失败: {e}.")
            preloaded_train_phreatic_cache = None

    ckpt_dir = 'checkpoints111111'
    figs_dir = 'fig1111111'
    os.makedirs(figs_dir, exist_ok=True)

    # ===================== 开始训练（只用训练集数据约束） =====================
    # ===================== 训练 or 直接加载 best checkpoint =====================
    # 如果你已经训练过并且 checkpoints_parametric/best_route1.pt 存在，默认会直接加载并进入预测阶段（避免重复训练）。
    FORCE_TRAIN = False  # 修改了 g(t) 与 v-正则，建议重新训练；如仅想用旧best预测可改 False  # 想强制重新训练就改 True
    best_path = os.path.join(ckpt_dir, 'best_route1.pt')
    if (not FORCE_TRAIN) and os.path.exists(best_path):
        print(f"[INFO] Found best checkpoint: {best_path}. Skip training and load for prediction.")
        model = PINN_SpaceTime(width=128, depth=6, t0=0.0, t1=float(T_MAX), g_mode='exp', g_tau=1.0,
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
            use_relobralo=True, relobralo_warmup=3750,
            epochs=30000,
            lr=0.0003,
            lr_stage1_epoch=9000,
            lr_stage2_epoch=18000,
            lr_stage1=0.0001,
            lr_stage2=5e-05,
            n_pde=6000, n_bc=1024, t_cap_start=1.0, t_cap_ramp_epochs=9000,
            end_ratio_final=0.35, end_weight_power_final=2.0, bias_power_start=2.0,
            pde_ramp_epochs=0, pde_min_fac=1.0,
            data_delay_epochs=1500, data_ramp_epochs=3000, data_min_fac=0.0,
            seep_delay_epochs=600, seep_ramp_epochs=6000,
            seep_min_fac=0.40, w_pde=1.0, w_leftD=30.0, w_seep=15.0,  # w_leftD: 20→30，配合归一化g(t,v)强化左边界约束
            w_bed=2.0, w_top=2.0, w_data=8.0,

            # 关键：把“训练集多工况”的压力水头数据喂进去
            preloaded_field_cache=preloaded_cache,
            preloaded_val_field_cache=preloaded_val_cache if len(preloaded_val_cache) > 0 else None,
            preloaded_val_phreatic_cache=preloaded_val_phreatic_cache,
            use_field_constraint=True, field_vs_per_epoch=2,
            # （可选）开启：浸润线/渗出面数据约束（只从训练工况读取，避免泄漏到预测工况）
            use_data_constraint=bool(USE_PHREATIC_CONSTRAINT),
            phreatic_vs_per_epoch=3, phreatic_days_per_v=2, phreatic_single_v=None, preloaded_phreatic_cache=preloaded_train_phreatic_cache,
            w_field=8.0, n_field=128, field_days_per_epoch=1,
            field_huber_delta=1.0, field_psi_band=2.0, field_left_x_max=80.0,
            field_left_front_ratio=0.25, field_left_strip_ratio=0.20,
            # 采样桶参数：加大左侧近边界浸润锋带的采样覆盖
            field_wl_ratio=0.20, field_wl_z_band=18.0,        # 保留前沿带，但不让其淹没左内侧干舌区
            field_left_boundary_x_tol=8.0,                    # 关注 x<=8m 近边界区
            field_left_boundary_unsat_ratio=0.20,              # 保留近边界非饱和带，但不过度堆在 x=0
            field_left_boundary_z_band=35.0,                   # 近边界上部负压带
            field_dry_ratio=0.35, field_dry_x_max=60.0,
            field_dry_z_above_min=4.0, field_dry_z_above_max=28.0,
            field_dry_only_unsat=True,

            use_rar=True,
            rar_update_every=250, rar_warmup_epochs=800, rar_candidates=8000,
            rar_add=1000, rar_ratio_max=0.2, rar_freeze_epoch=18000,

            ckpt_dir=ckpt_dir, best_eval_every=600, val_mode='field',
            # 验证：使用验证集全部可用天数，并对后期天数给予更高权重
            val_days=None, val_progress_fracs=None, val_progress_weights=None,
            val_use_all_days=True, val_late_weight_power=2.0, val_late_weight_gain=1.0, val_equal_weight_by_v=True,
            front_x_max=80.0
        )
        model.eval()  # 训练完进入预测阶段

    print("\n[OK] 多工况（训练集）联合训练结束。下面开始对未见工况做预测。\n")

    # =========================================================================
    # 批量遍历预测工况：自动识别"库水位上升xxmd"，批量导出压力水头/浸润线/成图
    # =========================================================================
    # ---------- 预测配置（请修改为你的实际路径） ----------
    # 浸润线真值文件夹：里面放 "库水位上升4.7md.csv" / "库水位上升2.0md.xlsx" 等
    OUTPUT_ROOT_DIR = r"G:\Software\Pycharm\Project1\3.24上升\上升修改vg"
    PHREATIC_CSV_DIR = r"G:\Software\Pycharm\Project1\3.24上升\补充外推数据\修改vg函数\外推浸润线"
    # 压力水头文件夹：里面放 "库水位上升4.7md/" 子目录，子目录内是 Day*.xlsx
    PRESSURE_ROOT_DIR_PRED = r"G:\Software\Pycharm\Project1\3.24上升\补充外推数据\修改vg函数\写入数据"

    WRITE_ABS_ERROR_COL  = False          # 是否在 Excel 里写误差列
    PRESSURE_SHEET_NAME  = 0              # Excel sheet 名或索引
    PRED_COL_NAME        = "PINN_Prediction"
    ERR_COL_NAME         = "Absolute_Error"
    PH_NX_PRED           = 600            # 浸润线导出：x 插值点数
    PH_NZ_PRED           = 240            # 浸润线导出：z 扫描点数
    PH_SMOOTH_K          = 9              # 浸润线平滑窗口
    PH_METHOD            = "scan"         # 浸润线提取方法

    DRAW_FIGURES         = True           # 是否成图
    FIG_EVERY_N_DAYS     = 1              # 每隔 N 天出一张图（1 = 每天）
    FIG_NX               = 240
    FIG_NZ               = 120
    FIG_DPI              = 200
    FIG_TRUE_STYLE       = 'both'         # 真值浸润线显示方式：'line'/'scatter'/'both'
    FIG_TRUE_STRIDE      = 3              # 散点稀疏步长
    FIG_ADD_LEFT_SEEPAGE_FACE = True
    FIG_ADD_SE_LINE      = False
    FIG_SE_LEVEL         = 0.99
    FIG_ADD_SCAN_LINE    = False

    # ---------- 辅助函数 ----------
    def _parse_case_info_from_name(name: str):
        """从文件/文件夹名解析 (direction, rate_token)，上升代码只匹配上升方向。"""
        s = str(name)
        pats = [
            ("rising", r"库水位\s*上升\s*([0-9]+(?:\.[0-9]+)?)\s*md"),
            ("rising", r"上升\s*([0-9]+(?:\.[0-9]+)?)\s*md"),
            ("rising", r"上升\s*([0-9]+(?:\.[0-9]+)?)"),
        ]
        for direction, pat in pats:
            m = re.search(pat, s)
            if m:
                return direction, m.group(1)
        # 兜底：只有数字+md 且无方向词，默认 rising
        m = re.search(r"([0-9]+(?:\.[0-9]+)?)\s*md", s)
        if m and not re.search(r"下降", s):
            return "rising", m.group(1)
        return None

    def _case_key(direction, tok):
        return str(direction), round(float(tok), 6)

    def _format_v_token(v_abs):
        return f"{float(v_abs):.6f}".rstrip("0").rstrip(".")

    def _rising_max_day(v_abs, rise_dh):
        """floor(rise_dh / v_abs)：上升工况最大有效天数。"""
        v_abs = abs(float(v_abs))
        if v_abs <= 0.0:
            return 0
        return int(math.floor(float(rise_dh) / v_abs + 1e-12))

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
            print(f"[WARN] PRESSURE_ROOT_DIR_PRED not found: {pressure_root}")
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
        """从浸润线文件中按 day 列读出各天对应的 x 坐标数组，供浸润线导出时对齐真值 x。"""
        ext = os.path.splitext(ph_file)[1].lower()
        if ext == ".csv":
            df_ph = pd.read_csv(ph_file)
        elif ext in [".xlsx", ".xls"]:
            df_ph = pd.read_excel(ph_file, sheet_name=0)
        else:
            raise ValueError(f"Unsupported phreatic file extension: {ph_file}")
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
        x_col_ph   = pick_ph(["x", "x_m", "x (m)", "x(m)"])
        day_col_ph = pick_ph(["day", "t", "time", "day_index", "dayid"])
        if x_col_ph is None:
            raise ValueError(f"Cannot find x column in {ph_file}. Columns={list(df_ph.columns)}")
        if day_col_ph is None:
            xarr = df_ph[x_col_ph].to_numpy(dtype=float).reshape(-1)
            xarr = np.unique(np.asarray(xarr, dtype=float)); xarr.sort()
            return None, xarr
        out_xref = {}
        for d_val, g_val in df_ph.groupby(day_col_ph):
            try:
                dd = int(float(d_val))
            except Exception:
                continue
            xarr = g_val[x_col_ph].to_numpy(dtype=float).reshape(-1)
            xarr = np.unique(np.asarray(xarr, dtype=float)); xarr.sort()
            if xarr.size >= 2:
                out_xref[int(dd)] = xarr
        allx = df_ph[x_col_ph].to_numpy(dtype=float).reshape(-1)
        allx = np.unique(np.asarray(allx, dtype=float)); allx.sort()
        return out_xref if len(out_xref) > 0 else None, allx

    def ensure_dir(p):
        os.makedirs(p, exist_ok=True)

    # ---------- 开始批量预测 ----------
    rise_dh = float(_DELTAH_TARGET)   # = H_TARGET - H_START = 30 m

    ph_files = discover_phreatic_files_pred(PHREATIC_CSV_DIR)
    pr_dirs  = discover_pressure_case_dirs_pred(PRESSURE_ROOT_DIR_PRED)

    keys        = sorted(set(ph_files.keys()) & set(pr_dirs.keys()),  key=lambda x: (x[0], x[1]))
    missing_ph  = sorted(set(pr_dirs.keys())  - set(ph_files.keys()), key=lambda x: (x[0], x[1]))
    missing_pr  = sorted(set(ph_files.keys()) - set(pr_dirs.keys()),  key=lambda x: (x[0], x[1]))

    print(f"[INFO] Found phreatic files:           {len(ph_files)}")
    print(f"[INFO] Found pressure case dirs:       {len(pr_dirs)}")
    print(f"[INFO] Matched prediction cases (run): {len(keys)}  Cases={keys}")
    if missing_ph:
        print(f"[WARN] Pressure cases with NO phreatic file: {missing_ph}")
    if missing_pr:
        print(f"[WARN] Phreatic files with NO pressure folder: {missing_pr}")

    ensure_dir(OUTPUT_ROOT_DIR)

    for direction, vk in keys:
        v_abs    = float(vk)
        v_tok    = _format_v_token(v_abs)
        # 上升工况 signed_v 始终为正
        signed_v = float(v_abs)

        case_out_dir    = os.path.join(OUTPUT_ROOT_DIR, f"库水位上升{v_tok}md预测情况")
        out_pressure_dir = os.path.join(case_out_dir, "压力水头预测")
        out_phreatic_dir = os.path.join(case_out_dir, "浸润线预测")
        out_metrics_dir  = os.path.join(case_out_dir, "metrics")
        out_fig_dir      = os.path.join(case_out_dir, "figures")
        ensure_dir(out_pressure_dir)
        ensure_dir(out_phreatic_dir)
        ensure_dir(out_metrics_dir)
        ensure_dir(out_fig_dir)

        ph_path = ph_files[(direction, vk)]
        pr_dir  = pr_dirs[(direction, vk)]

        # 读取真值浸润线缓存（对比成图 / 指标计算用）
        true_ph_cache = {}
        try:
            true_ph_cache = build_phreatic_cache_from_table(ph_path)
        except Exception as e:
            print(f"[WARN] Cannot build true phreatic cache from {ph_path}: {e}")

        print("\n" + "=" * 80)
        print(f"[CASE] 库水位上升{v_tok}md")
        print(f"       signed_v    = {signed_v}")
        print(f"       phreatic_in = {ph_path}")
        print(f"       pressure_in = {pr_dir}")
        print(f"       out_dir     = {case_out_dir}")

        day_xlsx_list = list_day_excels_pred(pr_dir)
        if not day_xlsx_list:
            print(f"[WARN] No Day*.xlsx found in: {pr_dir}  -> skip.")
            continue

        # 按工况时长截断（与下降代码对称：floor(rise_dh / v)）

        original_days = [d for d, _ in day_xlsx_list]
        H_EXTRAP = 36.0  # 和上面一致
        day_max_extrap = int(math.floor(H_EXTRAP / v_abs + 1e-12))
        day_xlsx_list = [(d, fp) for d, fp in day_xlsx_list if int(d) <= day_max_extrap]
        filtered_days = [d for d, _ in day_xlsx_list]

        print(f"[INFO] Days before truncation = {original_days[:12]}{'...' if len(original_days) > 12 else ''} (n={len(original_days)})")
        print(f"[INFO] Days after  truncation = {filtered_days[:12]}{'...' if len(filtered_days) > 12 else ''} (n={len(filtered_days)})")
        if not day_xlsx_list:
            print(f"[WARN] After truncation, no valid days remain -> skip.")
            continue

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
                if isinstance(met, dict) and "mae" in met:
                    msg += f" | MAE={met['mae']:.4e} RMSE={met['rmse']:.4e} MAX={met['max_abs']:.4e} R2={met['r2']:.4f}"
                print(msg)
            except Exception as e:
                print(f"[WARN] Pressure excel failed Day{day}: {e}")

        if pressure_metrics:
            try:
                pd.DataFrame(pressure_metrics).to_csv(
                    os.path.join(out_metrics_dir, f"pressure_metrics_rising_v{v_tok}.csv"),
                    index=False, encoding="utf-8-sig")
            except Exception as e:
                print(f"[WARN] Write pressure metrics csv failed: {e}")

        # ---- B) 批量导出浸润线预测 Excel + 指标计算 ----
        try:
            xref_by_day, xref_global = read_xref_by_day_from_phreatic_file(ph_path)
        except Exception as e:
            print(f"[WARN] Cannot parse phreatic x_ref from {ph_path}: {e}")
            xref_by_day, xref_global = None, np.linspace(0.0, float(DOMAIN_L), 401)

        ph_rows    = []
        prev_curve = None
        for day in days:
            # B-1) 导出预测浸润线到 Excel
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

            # B-2) 逐天浸润线误差指标（真值 vs 预测）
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
                        # 逐天真值 vs 预测浸润线对比 Excel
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

            # ---- C) 成图（ψ 等值线 + 浸润线对比） ----
            if bool(DRAW_FIGURES) and (int(day) % int(max(1, FIG_EVERY_N_DAYS)) == 0):
                try:
                    true_line = true_ph_cache.get(int(day), None) if isinstance(true_ph_cache, dict) else None
                    fig_path  = os.path.join(out_fig_dir, f"Day{int(day)}_psi_phreatic.png")
                    plot_cloud_and_phreatic(
                        model, t_val=float(day), v_val=float(signed_v),
                        nx=int(FIG_NX), nz=int(FIG_NZ), method=PH_METHOD,
                        true_line=true_line, true_style=str(FIG_TRUE_STYLE),
                        true_stride=int(FIG_TRUE_STRIDE),
                        add_left_seepage_face=bool(FIG_ADD_LEFT_SEEPAGE_FACE),
                        add_scan_line=bool(FIG_ADD_SCAN_LINE), psi_level=0.0,
                        save_path=fig_path, show=False, dpi=int(FIG_DPI),
                        prev_curve=prev_curve)
                    print(f"[FIG ] Day{int(day):>3d} -> {fig_path}")
                    # 更新 prev_curve（用于相邻天浸润线对比叠绘）
                    try:
                        from_cache = true_ph_cache.get(int(day)) if isinstance(true_ph_cache, dict) else None
                        prev_curve = from_cache
                    except Exception:
                        pass
                except Exception as e:
                    print(f"[WARN] Figure failed Day{day}: {e}")

        # 汇总浸润线指标到 CSV
        if ph_rows:
            try:
                pd.DataFrame(ph_rows).to_csv(
                    os.path.join(out_metrics_dir, f"phreatic_metrics_rising_v{v_tok}.csv"),
                    index=False, encoding="utf-8-sig")
                print(f"[METRICS] Phreatic metrics saved -> {out_metrics_dir}")
            except Exception as e:
                print(f"[WARN] Write phreatic metrics csv failed: {e}")

        print(f"[DONE] case 库水位上升{v_tok}md finished.")

    print("\n[DONE] 全部预测工况处理完毕。")