# -*- coding: utf-8 -*-
"""Standalone steady Richards PINN to generate a physically-consistent initial field (t=0).

Rising-case initial steady field with full-height Dirichlet on the left boundary.
Strategy: [Physics & Boundary First] -> [Data Fine-tuning]
v6-left-fullD:
- Stage 1: grouped losses consistent with the drawdown steady-IC code; field-data is disabled.
- Stage 2: grouped losses use L_pde / L_bc / L_data.
- The left boundary x=0 is treated as a full-height constant-head boundary: psi(0,z)=H_START-z.
- No seepage-face / noflow loss is used on the exposed part, because the uploaded Day0 field shows the entire left boundary is Dirichlet.
- Global mass balance is removed from dynamic weighting and can only be added with a fixed coefficient.
- Sampling / front-point enrichment / best-model selection are kept identical to the drawdown steady-IC template.
"""

import os
import math
import copy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam
from torch.autograd import grad
import pandas as pd

# -------------------------
# 1) Reproducibility + device
# -------------------------
SEED = 2025
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[INFO] Using device (rising IC aligned with drawdown strategy): {device}")

torch.set_default_dtype(torch.float32)

# -------------------------
# 2) Geometry / boundary constants
# -------------------------
DOMAIN_L = 400.0
Z_TOP = 220.0
Z0_BED = 120.0

H_START = 145.0  # left reservoir at t=0 (rising case steady initial field)
H2 = 157.0  # far-field head at x=L (match rising case)

THETA_DEG = 2.3
THETA_RAD = THETA_DEG * math.pi / 180.0
TAN_THETA = math.tan(THETA_RAD)
SIN_THETA = math.sin(THETA_RAD)
COS_THETA = math.cos(THETA_RAD)
SEC_THETA = 1.0 / COS_THETA

# -------------------------
# 3) Physical / numerical constants
# -------------------------
PSI_RANGE = 80.0
CLAMP_BC = 2.0 * PSI_RANGE

VG = {
    "Ks": 0.696,  # m/d
    "a_kpa": 10.0,  # kPa
    "n": 2.0,
    "m": 0.5,
}

KPA_PER_M = 9.80665
SOFTPLUS_BETA_SUC = 5.0
SAT_BLEND_K = 30.0

K_EPS = 1e-4
CLAMP_QN = 10.0 * VG["Ks"]

# --- dimensionless scaling ---
PSI_SCALE = PSI_RANGE
Q_SCALE = VG["Ks"]
PDE_SCALE = DOMAIN_L / (VG["Ks"] + 1e-12)


# -------------------------
# 4) Geometry helpers + samplers
# -------------------------

def z_bed(x: torch.Tensor) -> torch.Tensor:
    return torch.full_like(x, float(Z0_BED)) + x * float(TAN_THETA)


def sample_interior(n: int, *, left_bias_ratio: float = 0.45, left_x_max: float = 80.0, z_bias_power: float = 1.5):
    n = int(n)
    left_bias_ratio = float(np.clip(left_bias_ratio, 0.0, 1.0))
    left_x_max = float(np.clip(left_x_max, 1e-6, DOMAIN_L))

    n_left = int(round(n * left_bias_ratio))
    n_uni = n - n_left

    x_left = torch.rand(n_left, 1, device=device) * left_x_max
    x_uni = torch.rand(n_uni, 1, device=device) * DOMAIN_L
    x = torch.cat([x_left, x_uni], dim=0)
    x = x[torch.randperm(n, device=device)]

    zb = z_bed(x)
    u = torch.rand_like(x).pow(float(max(1e-6, z_bias_power)))
    z = zb + u * (float(Z_TOP) - zb)

    x = x.detach().requires_grad_(True)
    z = z.detach().requires_grad_(True)
    return x, z


def sample_left_submerged(n: int):
    """Sample the full-height left boundary x=0 for Dirichlet enforcement.

    For the uploaded Day0 steady field, the entire left boundary is a constant-head boundary,
    not a submerged/exposed split.
    """
    n = int(n)
    x = torch.zeros(n, 1, device=device)
    z0 = float(Z0_BED)
    z1 = float(Z_TOP)
    z = z0 + torch.rand(n, 1, device=device) * max(1e-9, (z1 - z0))
    return x.detach().requires_grad_(True), z.detach().requires_grad_(True)


def sample_left_exposed(n: int, *, band_ratio: float = 0.7, band_dz: float = 15.0):
    n = int(n)
    x = torch.zeros(n, 1, device=device)

    zmin = float(max(H_START, Z0_BED))
    zmax = float(Z_TOP)

    nb = int(round(n * float(np.clip(band_ratio, 0.0, 1.0))))
    nu = n - nb

    z_band = zmin + torch.rand(nb, 1, device=device) * float(band_dz)
    z_uni = zmin + torch.rand(nu, 1, device=device) * max(1e-9, (zmax - zmin))

    z = torch.cat([z_band, z_uni], dim=0)
    z = torch.clamp(z, min=zmin + 1e-3, max=zmax)

    idx = torch.randperm(n, device=device)
    x, z = x[idx], z[idx]

    return x.detach().requires_grad_(True), z.detach().requires_grad_(True)


def sample_top(n: int):
    n = int(n)
    x = torch.rand(n, 1, device=device) * DOMAIN_L
    z = torch.full_like(x, float(Z_TOP))
    return x.detach().requires_grad_(True), z.detach().requires_grad_(True)


def sample_bed(n: int):
    n = int(n)
    x = torch.rand(n, 1, device=device) * DOMAIN_L
    z = z_bed(x)
    return x.detach().requires_grad_(True), z.detach().requires_grad_(True)


# -------------------------
# 5) Analytical VG/Mualem K(psi)
# -------------------------

def vg_K_mualem(
        psi: torch.Tensor,
        *,
        Ks: float,
        a_kpa: float,
        n: float,
        m: float,
        sat_blend_k: float = SAT_BLEND_K,
        beta_suc: float = SOFTPLUS_BETA_SUC,
        eps_pow: float = 1e-12,
) -> torch.Tensor:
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


# -------------------------
# 6) Model: hard far-field BC at x=L
# -------------------------

def _mlp2(width: int, depth: int) -> nn.Module:
    layers = [nn.Linear(2, width), nn.Tanh()]
    for _ in range(max(0, depth - 2)):
        layers += [nn.Linear(width, width), nn.Tanh()]
    layers += [nn.Linear(width, 1)]
    return nn.Sequential(*layers)


class SteadyRichardsPINN(nn.Module):
    """psi(x,z) with hard constraint psi(L,z)=H2-z."""

    def __init__(self, width: int = 128, depth: int = 6, *, zero_init_last: bool = True):
        super().__init__()
        self.net = _mlp2(width, depth)

        self.register_buffer("x0", torch.tensor(0.0))
        self.register_buffer("x1", torch.tensor(float(DOMAIN_L)))
        self.register_buffer("z0", torch.tensor(float(Z0_BED)))
        self.register_buffer("z1", torch.tensor(float(Z_TOP)))

        if zero_init_last:
            last = None
            for m in self.net.modules():
                if isinstance(m, nn.Linear):
                    last = m
            if last is not None:
                nn.init.zeros_(last.weight)
                nn.init.zeros_(last.bias)

    def forward(self, x: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        xs = 2.0 * (x - self.x0) / (self.x1 - self.x0 + 1e-12) - 1.0
        zs = 2.0 * (z - self.z0) / (self.z1 - self.z0 + 1e-12) - 1.0
        N = self.net(torch.cat([xs, zs], dim=1))
        delta = PSI_RANGE * torch.tanh(N)
        fac_right = (self.x1 - x) / (self.x1 - self.x0 + 1e-12)
        psi = (float(H2) - z) + fac_right * delta
        return torch.clamp(psi, -CLAMP_BC, CLAMP_BC)


# -------------------------
# 7) Residuals & losses
# -------------------------

def grads_xz(model: nn.Module, x: torch.Tensor, z: torch.Tensor, *, create_graph: bool):
    psi = model(x, z)
    psi_x, psi_z = grad(
        psi.sum(),
        (x, z),
        create_graph=bool(create_graph),
        retain_graph=bool(create_graph),
        allow_unused=False,
    )
    return psi, psi_x, psi_z


def flux_qx_qz(model: nn.Module, x: torch.Tensor, z: torch.Tensor, *, create_graph: bool):
    psi, px, pz = grads_xz(model, x, z, create_graph=create_graph)
    K = vg_K_mualem(psi, Ks=VG["Ks"], a_kpa=VG["a_kpa"], n=VG["n"], m=VG["m"])
    qx = -K * px
    qz = -K * (pz + 1.0)
    return psi, qx, qz


def pde_div_q(model: nn.Module, x: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    psi, px, pz = grads_xz(model, x, z, create_graph=True)
    K = vg_K_mualem(psi, Ks=VG["Ks"], a_kpa=VG["a_kpa"], n=VG["n"], m=VG["m"])
    qx = -K * px
    qz = -K * (pz + 1.0)
    dqxdx = grad(qx, x, grad_outputs=torch.ones_like(qx), create_graph=True, retain_graph=True)[0]
    dqzdz = grad(qz, z, grad_outputs=torch.ones_like(qz), create_graph=True, retain_graph=True)[0]
    return dqxdx + dqzdz


def loss_pde(model: nn.Module, n: int) -> torch.Tensor:
    x, z = sample_interior(int(n))
    r = pde_div_q(model, x, z)
    r_hat = r * float(PDE_SCALE)
    return torch.mean(r_hat ** 2)


def loss_left_dirichlet(model: nn.Module, n: int) -> torch.Tensor:
    x, z = sample_left_submerged(int(n))
    psi = model(x, z)
    target = float(H_START) - z
    e_hat = (psi - target) / float(PSI_SCALE)
    return torch.mean(e_hat ** 2)


def loss_left_seepage_face(model: nn.Module, n: int) -> torch.Tensor:
    """Unused in this full-left-Dirichlet version.

    Kept only for backward compatibility with helper code. The actual training loop no longer
    includes a seepage-face / exposed-boundary loss, because the uploaded Day0 field indicates
    the entire left boundary is Dirichlet.
    """
    return torch.tensor(0.0, device=device)


def loss_top_noflow(model: nn.Module, n: int) -> torch.Tensor:
    x, z = sample_top(int(n))
    psi, _, qz = flux_qx_qz(model, x, z, create_graph=True)
    K = vg_K_mualem(psi, Ks=VG["Ks"], a_kpa=VG["a_kpa"], n=VG["n"], m=VG["m"])
    e = qz / (K + float(K_EPS))
    return torch.mean(e ** 2)


def loss_bed_noflow(model: nn.Module, n: int) -> torch.Tensor:
    x, z = sample_bed(int(n))
    psi, qx, qz = flux_qx_qz(model, x, z, create_graph=True)
    K = vg_K_mualem(psi, Ks=VG["Ks"], a_kpa=VG["a_kpa"], n=VG["n"], m=VG["m"])
    qn = qx * float(SIN_THETA) - qz * float(COS_THETA)
    e = qn / (K + float(K_EPS))
    return torch.mean(e ** 2)


def _load_day0_dataframe(file_path: str, x_col='X', z_col='Y', psi_col='Pressure Head'):
    if not file_path or not os.path.exists(file_path):
        print(f"[WARN] 文件不存在: {file_path}")
        return None, None, None, None

    if file_path.lower().endswith('.xlsx') or file_path.lower().endswith('.xls'):
        df = pd.read_excel(file_path)
    else:
        df = pd.read_csv(file_path)

    df.columns = [str(c).strip() for c in df.columns]
    day_cols = [c for c in df.columns if 'day' in c.lower()]
    if day_cols:
        df = df[df[day_cols[0]].astype(str).str.contains('Day 0|0', case=False, na=False)]

    x_c = next((c for c in df.columns if c.lower() in ['x_m', 'x(m)', 'x_m']), x_col)
    z_c = next((c for c in df.columns if c.lower() in ['y_m', 'z', 'y(m)', 'z(m)']), z_col)
    p_c = next(
        (c for c in df.columns if c.lower() in ['pressure_head', 'pressure head', 'pressurehead', 'phead', 'head']),
        psi_col)

    if len(df) == 0 or x_c not in df.columns or z_c not in df.columns or p_c not in df.columns:
        print(f"[WARN] 数据匹配失败。当前列名: {list(df.columns)}")
        return None, None, None, None

    return df.copy(), x_c, z_c, p_c


def load_day0_field_data(file_path: str, x_col='X', z_col='Y', psi_col='Pressure Head',
                         n_sparse_points=45, sample_strategy='borehole',
                         add_front_points: bool = True,
                         front_xs=(5.0, 20.0, 50.0),
                         front_n_per_x: int = 6):
    try:
        df_all, x_c, z_c, p_c = _load_day0_dataframe(file_path, x_col=x_col, z_col=z_col, psi_col=psi_col)
        if df_all is None:
            return None, None, None

        original_len = len(df_all)
        df = df_all.copy()

        if n_sparse_points is not None and n_sparse_points > 0 and original_len > n_sparse_points:
            if sample_strategy == 'borehole':
                borehole_xs = [100.0, 200.0, 300.0]
                n_per_hole = max(1, n_sparse_points // len(borehole_xs))

                selected_indices = []
                work = df_all[[x_c, z_c, p_c]].copy()
                for bx in borehole_xs:
                    work['dist'] = (work[x_c] - bx).abs()
                    closest_idx = work.nsmallest(n_per_hole, 'dist').index.tolist()
                    selected_indices.extend(closest_idx)
                selected_indices = list(dict.fromkeys(selected_indices))
                df = df_all.loc[selected_indices].copy()
            elif sample_strategy == 'random':
                df = df_all.sample(n=n_sparse_points, random_state=SEED).copy()

        extra_count = 0
        if bool(add_front_points) and front_xs is not None and len(front_xs) > 0 and int(front_n_per_x) > 0:
            unique_x = np.sort(df_all[x_c].astype(np.float32).unique())
            extra_indices = []
            q = np.linspace(0.08, 0.92, int(front_n_per_x))

            for fx in front_xs:
                x_pick = float(unique_x[np.argmin(np.abs(unique_x - float(fx)))])
                col = df_all[np.isclose(df_all[x_c].astype(np.float32).values, x_pick)].sort_values(z_c)
                if len(col) == 0:
                    continue
                if len(col) <= int(front_n_per_x):
                    extra_indices.extend(col.index.tolist())
                    continue

                z_vals = col[z_c].values.astype(np.float32)
                z_targets = np.quantile(z_vals, q)
                used_local = set()
                for zt in z_targets:
                    dist = np.abs(z_vals - float(zt))
                    order = np.argsort(dist)
                    pick_local = None
                    for oi in order:
                        idx = int(col.index[int(oi)])
                        if idx not in used_local:
                            pick_local = idx
                            used_local.add(idx)
                            break
                    if pick_local is not None:
                        extra_indices.append(pick_local)

            merged_idx = list(dict.fromkeys(df.index.tolist() + extra_indices))
            extra_count = max(0, len(merged_idx) - len(df.index))
            df = df_all.loc[merged_idx].copy()

        x_np = df[x_c].values.astype(np.float32)
        z_np = df[z_c].values.astype(np.float32)
        psi_np = df[p_c].values.astype(np.float32)

        x_t = torch.tensor(x_np, device=device).view(-1, 1).requires_grad_(False)
        z_t = torch.tensor(z_np, device=device).view(-1, 1).requires_grad_(False)
        psi_t = torch.tensor(psi_np, device=device).view(-1, 1).requires_grad_(False)

        print(
            f"[INFO] ✅ 成功加载数据！原全场 {original_len} 个点 -> 稀疏化({sample_strategy})基础点 {min(original_len, n_sparse_points) if n_sparse_points else original_len} 个"
            f" + 前缘加密 {extra_count} 个 -> 训练锚点 {len(x_np)} 个！")
        return x_t, z_t, psi_t
    except Exception as e:
        print(f"[WARN] 读取水头数据失败: {e}")
        return None, None, None


def load_day0_full_field_data(file_path: str, x_col='X', z_col='Y', psi_col='Pressure Head'):
    try:
        df_all, x_c, z_c, p_c = _load_day0_dataframe(file_path, x_col=x_col, z_col=z_col, psi_col=psi_col)
        if df_all is None:
            return None, None, None
        x_np = df_all[x_c].values.astype(np.float32)
        z_np = df_all[z_c].values.astype(np.float32)
        psi_np = df_all[p_c].values.astype(np.float32)
        x_t = torch.tensor(x_np, device=device).view(-1, 1).requires_grad_(False)
        z_t = torch.tensor(z_np, device=device).view(-1, 1).requires_grad_(False)
        psi_t = torch.tensor(psi_np, device=device).view(-1, 1).requires_grad_(False)
        print(f"[INFO] ✅ 全场 Day0 监督加载成功：{len(x_np)} 个点（仅用于 best 选模，不参与训练 loss）")
        return x_t, z_t, psi_t
    except Exception as e:
        print(f"[WARN] 读取全场 Day0 数据失败: {e}")
        return None, None, None


def loss_data_field(model: nn.Module, x_data: torch.Tensor, z_data: torch.Tensor,
                    psi_obs: torch.Tensor) -> torch.Tensor:
    if x_data is None or len(x_data) == 0:
        return torch.tensor(0.0, device=device)

    psi_pred = model(x_data, z_data)
    e_hat = (psi_pred - psi_obs) / float(PSI_SCALE)
    return torch.mean(e_hat ** 2)


# -------------------------
# 8) Stable ReLoBRaLo (for stage-2)
# -------------------------

class ReLoBRaLoStable:
    def __init__(
            self,
            n_losses: int,
            *,
            alpha: float = 0.5,
            rho: float = 0.9,
            temp: float = 1.0,
            floor: float = 1e-6,
            v_clip: float = 20.0,
            warmup: int = 0,
            device_: torch.device = device,
    ):
        self.n = int(n_losses)
        self.alpha = float(alpha)
        self.rho = float(rho)
        self.temp = float(temp)
        self.floor = float(floor)
        self.v_clip = float(v_clip)
        self.warmup = int(max(0, warmup))
        self.device = device_
        self.step_count = 0
        self.lambdas = torch.ones(self.n, device=self.device)
        self.L0 = None
        self.Lprev = None

    @torch.no_grad()
    def update(self, losses: list[torch.Tensor]) -> torch.Tensor:
        self.step_count += 1
        L = torch.stack([torch.nan_to_num(l.detach(), nan=1e6, posinf=1e6, neginf=1e6) for l in losses])
        L = torch.clamp(L, min=self.floor)

        if self.L0 is None:
            self.L0 = L.clone()
            self.Lprev = L.clone()
            return self.lambdas

        if self.step_count <= self.warmup:
            self.Lprev = L.clone()
            return self.lambdas

        rel0 = torch.log(L) - torch.log(self.L0)
        relp = torch.log(L) - torch.log(self.Lprev)
        v = self.alpha * rel0 + (1.0 - self.alpha) * relp
        v = torch.clamp(v, -self.v_clip, self.v_clip)

        probs = torch.softmax(v / max(self.temp, 1e-6), dim=0)
        lam_hat = float(self.n) * probs
        self.lambdas = self.rho * self.lambdas + (1.0 - self.rho) * lam_hat
        self.Lprev = L.clone()
        return self.lambdas


# -------------------------
# 9) Global mass balance via Gauss–Legendre
# -------------------------

def _gl_nodes_weights(n: int):
    n = int(n)
    xg, wg = np.polynomial.legendre.leggauss(n)
    xg = torch.tensor(xg, device=device, dtype=torch.float32).view(-1, 1)
    wg = torch.tensor(wg, device=device, dtype=torch.float32).view(-1, 1)
    return xg, wg


def _map_to_interval(xg: torch.Tensor, a: float, b: float):
    a = float(a)
    b = float(b)
    x = 0.5 * (b - a) * xg + 0.5 * (a + b)
    jac = 0.5 * (b - a)
    return x, jac


def global_flux_net(model: nn.Module, *, n_gl: int = 64, create_graph: bool = False) -> torch.Tensor:
    xg, wg = _gl_nodes_weights(int(n_gl))

    def _qx_qz(x: torch.Tensor, z: torch.Tensor):
        _, qx, qz = flux_qx_qz(model, x, z, create_graph=create_graph)
        return qx, qz

    zL, jacL = _map_to_interval(xg, float(Z0_BED), float(Z_TOP))
    xL = torch.zeros_like(zL).requires_grad_(True)
    zL = zL.requires_grad_(True)
    qxL, _ = _qx_qz(xL, zL)
    qnL = -qxL
    QL = jacL * torch.sum(wg * qnL)

    z0R = float(Z0_BED + DOMAIN_L * TAN_THETA)
    zR, jacR = _map_to_interval(xg, z0R, float(Z_TOP))
    xR = torch.full_like(zR, float(DOMAIN_L)).requires_grad_(True)
    zR = zR.requires_grad_(True)
    qxR, _ = _qx_qz(xR, zR)
    qnR = qxR
    QR = jacR * torch.sum(wg * qnR)

    xT, jacT = _map_to_interval(xg, 0.0, float(DOMAIN_L))
    zT = torch.full_like(xT, float(Z_TOP))
    xT = xT.requires_grad_(True)
    zT = zT.requires_grad_(True)
    _, qzT = _qx_qz(xT, zT)
    QT = jacT * torch.sum(wg * qzT)

    xB, jacB = _map_to_interval(xg, 0.0, float(DOMAIN_L))
    zB = z_bed(xB)
    xB = xB.requires_grad_(True)
    zB = zB.requires_grad_(True)
    qxB, qzB = _qx_qz(xB, zB)
    qnB = qxB * float(SIN_THETA) - qzB * float(COS_THETA)
    QB = float(SEC_THETA) * jacB * torch.sum(wg * qnB)

    return QL + QR + QT + QB


def global_mass_balance_metrics(model: nn.Module, *, n_gl: int = 64) -> dict:
    with torch.enable_grad():
        xg, wg = _gl_nodes_weights(int(n_gl))

        def _split(qn: torch.Tensor, jac: float):
            q_out = torch.clamp(qn, min=0.0)
            q_in = torch.clamp(-qn, min=0.0)
            Qin = float(jac) * torch.sum(wg * q_in)
            Qout = float(jac) * torch.sum(wg * q_out)
            return Qin, Qout

        zL, jacL = _map_to_interval(xg, float(Z0_BED), float(Z_TOP))
        xL = torch.zeros_like(zL).requires_grad_(True)
        zL = zL.requires_grad_(True)
        _, qxL, _ = flux_qx_qz(model, xL, zL, create_graph=False)
        qnL = -qxL
        QinL, QoutL = _split(qnL, jacL)

        z0R = float(Z0_BED + DOMAIN_L * TAN_THETA)
        zR, jacR = _map_to_interval(xg, z0R, float(Z_TOP))
        xR = torch.full_like(zR, float(DOMAIN_L)).requires_grad_(True)
        zR = zR.requires_grad_(True)
        _, qxR, _ = flux_qx_qz(model, xR, zR, create_graph=False)
        qnR = qxR
        QinR, QoutR = _split(qnR, jacR)

        xT, jacT = _map_to_interval(xg, 0.0, float(DOMAIN_L))
        zT = torch.full_like(xT, float(Z_TOP))
        xT = xT.requires_grad_(True)
        zT = zT.requires_grad_(True)
        _, _, qzT = flux_qx_qz(model, xT, zT, create_graph=False)
        qnT = qzT
        QinT, QoutT = _split(qnT, jacT)

        xB, jacB = _map_to_interval(xg, 0.0, float(DOMAIN_L))
        zB = z_bed(xB)
        xB = xB.requires_grad_(True)
        zB = zB.requires_grad_(True)
        _, qxB, qzB = flux_qx_qz(model, xB, zB, create_graph=False)
        qnB = qxB * float(SIN_THETA) - qzB * float(COS_THETA)
        QinB, QoutB = _split(qnB, float(SEC_THETA) * jacB)

        Qin = QinL + QinR + QinT + QinB
        Qout = QoutL + QoutR + QoutT + QoutB
        Qnet = Qout - Qin
        mbe = float(torch.abs(Qnet) / (Qin + Qout + 1e-12))

    return {
        "Q_in": float(Qin.detach().item()),
        "Q_out": float(Qout.detach().item()),
        "Q_net": float(Qnet.detach().item()),
        "MBE": float(mbe),
    }


def loss_global_mass_balance(model: nn.Module, *, n_gl: int = 64) -> torch.Tensor:
    Qnet = global_flux_net(model, n_gl=int(n_gl), create_graph=True)
    Qref = float(VG["Ks"]) * float(Z_TOP - Z0_BED) + 1e-12
    return (Qnet / Qref) ** 2


# -------------------------
# 10) Training (curriculum + optional GMB penalty)
# -------------------------

def train_steady_ic(
        *,
        epochs: int = 12000,
        lr_stage1: float = 3e-4,
        lr_stage2: float = 1e-4,

        # 🚀 延长物理训练期，让物理规律有足够的时间消化
        stage1_epochs: int = 2500,

        n_pde: int = 6000,
        n_bc: int = 1536,
        csv_path: str = None,
        n_sparse_points: int = 45,
        sample_strategy: str = 'borehole',
        add_front_points: bool = True,
        front_xs=(5.0, 20.0, 50.0),
        front_n_per_x: int = 6,
        best_eval_every: int = 50,
        ckpt_path: str = r"E:\ZZy\PINN\初始浸润场\steady_init_t0_fullLeftzubnzgg.pt",
        print_every: int = 200,

        # 分组内静态权重：与主训练代码保持一致
        w1_pde: float = 1.0,
        w1_D: float = 20.0,
        w1_seep: float = 10.0,  # unused in this full-left-Dirichlet version
        w1_bed: float = 2.0,
        w1_top: float = 2.0,
        w1_data: float = 8.0,

        use_dynamic_stage2: bool = True,
        rel_alpha: float = 0.5,
        rel_rho: float = 0.9,
        rel_temp: float = 1.0,
        rel_floor: float = 1e-6,
        rel_vclip: float = 20.0,
        report_gmb: bool = True,
        gmb_n_gl: int = 64,
        use_gmb_loss_stage2: bool = False,
        w_gmb_fixed_stage1: float = 0.0,
        w_gmb_fixed_stage2: float = 0.0,
        grad_clip: float = 5.0,
):
    os.makedirs(os.path.dirname(ckpt_path), exist_ok=True)

    model = SteadyRichardsPINN(width=128, depth=6, zero_init_last=True).to(device)
    model.train()
    opt = Adam(model.parameters(), lr=float(lr_stage1))

    # 引入 Cosine 退火，压榨 Stage 2 极限精度
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=(epochs - stage1_epochs), eta_min=1e-6)

    balancer = None
    best_score = float("inf")
    best_state = None

    x_data, z_data, psi_obs = load_day0_field_data(
        csv_path,
        n_sparse_points=n_sparse_points,
        sample_strategy=sample_strategy,
        add_front_points=add_front_points,
        front_xs=front_xs,
        front_n_per_x=front_n_per_x,
    )
    x_full, z_full, psi_full = load_day0_full_field_data(csv_path)

    def _full_field_rmse_m() -> float:
        if x_full is None or len(x_full) == 0:
            return float("inf")
        with torch.no_grad():
            lfull = loss_data_field(model, x_full, z_full, psi_full)
        return float(PSI_SCALE) * math.sqrt(max(float(lfull.detach().item()), 0.0))

    for ep in range(1, int(epochs) + 1):
        opt.zero_grad(set_to_none=True)

        lpde = loss_pde(model, int(n_pde))
        lD = loss_left_dirichlet(model, int(n_bc))
        lsf = torch.tensor(0.0, device=device)
        lbed = loss_bed_noflow(model, int(n_bc))
        ltop = loss_top_noflow(model, int(n_bc))
        ldata = loss_data_field(model, x_data, z_data, psi_obs)

        lgmb = loss_global_mass_balance(model, n_gl=int(gmb_n_gl)) if (
                use_gmb_loss_stage2 or w_gmb_fixed_stage1 > 0 or w_gmb_fixed_stage2 > 0) else None

        if ep <= int(stage1_epochs):
            # ----- Stage-1: full-left-Dirichlet version; data term disabled -----
            L_pde = float(w1_pde) * lpde
            L_bc = float(w1_D) * lD + float(w1_bed) * lbed + float(w1_top) * ltop
            L_data = 0.0 * ldata

            total = L_pde + L_bc + L_data
            if lgmb is not None and float(w_gmb_fixed_stage1) > 0:
                total = total + float(w_gmb_fixed_stage1) * lgmb

            lambdas_info = {
                "stage": 1,
                "group_weights": {"pde": 1.0, "bc": 1.0, "data": 0.0},
                "within_bc": {"leftD": float(w1_D), "bed": float(w1_bed), "top": float(w1_top)},
                "within_groups": {"pde": float(w1_pde), "field_data": 0.0},
                "gmb_fixed": float(w_gmb_fixed_stage1),
            }

        else:
            # ----- Stage-2: grouped dynamic weighting without seepage-face term -----
            if ep == int(stage1_epochs) + 1:
                for pg in opt.param_groups:
                    pg["lr"] = float(lr_stage2)

            L_pde = float(w1_pde) * lpde
            L_bc = float(w1_D) * lD + float(w1_bed) * lbed + float(w1_top) * ltop
            L_data = float(w1_data) * ldata

            dyn_losses = [L_pde, L_bc, L_data]
            dyn_names = ["L_pde", "L_bc", "L_data"]

            if bool(use_dynamic_stage2):
                if balancer is None:
                    balancer = ReLoBRaLoStable(
                        len(dyn_losses), alpha=float(rel_alpha), rho=float(rel_rho),
                        temp=float(rel_temp), floor=float(rel_floor), v_clip=float(rel_vclip),
                        warmup=0, device_=device,
                    )
                lambdas = balancer.update(dyn_losses)
                total = sum(lam * li for lam, li in zip(lambdas, dyn_losses))
                lambdas_info = {
                    "stage": 2,
                    "group_lambdas": {k: float(v) for k, v in zip(dyn_names, lambdas.detach().cpu().numpy().tolist())},
                    "within_bc": {"leftD": float(w1_D), "bed": float(w1_bed), "top": float(w1_top)},
                    "within_groups": {"pde": float(w1_pde), "field_data": float(w1_data)},
                    "gmb_fixed": float(w_gmb_fixed_stage2) if bool(use_gmb_loss_stage2) else 0.0,
                }
            else:
                total = L_pde + L_bc + L_data
                lambdas_info = {
                    "stage": 2,
                    "group_lambdas": {"L_pde": 1.0, "L_bc": 1.0, "L_data": 1.0},
                    "within_bc": {"leftD": float(w1_D), "bed": float(w1_bed), "top": float(w1_top)},
                    "within_groups": {"pde": float(w1_pde), "field_data": float(w1_data)},
                    "gmb_fixed": float(w_gmb_fixed_stage2) if bool(use_gmb_loss_stage2) else 0.0,
                }

            if bool(use_gmb_loss_stage2):
                if lgmb is None:
                    lgmb = loss_global_mass_balance(model, n_gl=int(gmb_n_gl))
                if float(w_gmb_fixed_stage2) > 0:
                    total = total + float(w_gmb_fixed_stage2) * lgmb

        if not torch.isfinite(total):
            print(f"[FATAL] Non-finite loss at ep={ep}. Stop.")
            break

        total.backward()
        if grad_clip is not None and float(grad_clip) > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=float(grad_clip))
        opt.step()

        # 🚀 改进：Stage 2 激活平滑学习率衰减
        if ep > int(stage1_epochs):
            scheduler.step()

        v = float(total.detach().item())

        if ep > int(stage1_epochs) and (ep == int(stage1_epochs) + 1 or ep % int(max(1, best_eval_every)) == 0):
            score_rmse_full = _full_field_rmse_m()
            if score_rmse_full < best_score:
                best_score = score_rmse_full
                best_state = copy.deepcopy(model.state_dict())
                torch.save({"model_state": best_state}, ckpt_path)

        if ep == 1 or (print_every and ep % int(print_every) == 0):
            errD_rms_m = float(PSI_SCALE) * math.sqrt(max(float(lD.detach().item()), 0.0))
            errData_rms_m = float(PSI_SCALE) * math.sqrt(max(float(ldata.detach().item()), 0.0))
            errFull_rms_m = _full_field_rmse_m() if (x_full is not None and len(x_full) > 0) else float("nan")

            msg = (
                f"[STEADY-IC rising-v6-fullLeftD] ep={ep:6d}/{epochs} loss={v:.4e} lr={opt.param_groups[0]['lr']:.2e} | "
                f"pde={lpde.item():.3e} D={lD.item():.3e} seep={lsf.item():.3e} data={ldata.item():.3e}"
            )
            print(msg)
            print(
                f"               -> RMS Dirichlet err: {errD_rms_m:.3f} m | RMS Sparse Train err: {errData_rms_m:.3f} m | RMS Full Day0 err: {errFull_rms_m:.3f} m")
            print(f"               -> weights: {lambdas_info} | best_full_rmse={best_score:.3f} m")
            if bool(report_gmb):
                mb = global_mass_balance_metrics(model, n_gl=int(gmb_n_gl))
                print(f"               -> GMB MBE={mb['MBE'] * 100:.3f}% (net={mb['Q_net']:.2e})")

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model


if __name__ == "__main__":
    MY_CSV_DATA_PATH = r"G:\Software\Pycharm\Project1\3.24上升\修改VG函数\小规模预测数据\压力水头数据\库水位上升4.0md\Day0.xlsx"

    train_steady_ic(
        epochs=12000,
        stage1_epochs=2500,
        csv_path=MY_CSV_DATA_PATH,
        n_sparse_points=45,
        sample_strategy='borehole',
        add_front_points=True,
        front_xs=(5.0, 20.0, 50.0),
        front_n_per_x=6,
        best_eval_every=50,
        lr_stage1=3e-4,
        lr_stage2=1e-4,
        n_pde=6000,
        n_bc=1536,
        use_dynamic_stage2=True,
        use_gmb_loss_stage2=False,
        report_gmb=True,
        grad_clip=5.0)