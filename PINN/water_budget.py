"""Spatial quadrature for Darcy discharge and storage, and integration over time."""
import math

import numpy as np
import torch


PSI_CUTS = np.array([-80., -40., -20., -10., -4., -2., -1., -.5,
                     -.2, -.05, 0., .05, .2, .5, 1., 2., 4., 10., 20., 40., 80.])


X_BREAKS = np.array([0., 1., 2., 4., 8., 16., 32., 64., 128., 200.,
                     272., 336., 368., 384., 392., 396., 398., 399., 400.])


BATCH = 16384


def tensor(m, a, grad=False):
    return torch.as_tensor(np.asarray(a), dtype=torch.float32,
                           device=m.device).reshape(-1, 1).requires_grad_(grad)


def field(m, model, x, z, t, v, gradients=False):
    result = []
    for start in range(0, len(x), BATCH):
        xx = tensor(m, x[start:start+BATCH], gradients)
        zz = tensor(m, z[start:start+BATCH], gradients)
        tt = torch.full_like(xx, float(t)).requires_grad_(gradients)
        vv = torch.full_like(xx, float(v))
        with torch.set_grad_enabled(gradients):
            psi = model(xx, zz, tt, vv)
            if gradients:
                px, pz, pt = torch.autograd.grad(psi.sum(), (xx, zz, tt))
                storage = m.vg_storage_M(psi) * pt
                k = m.K_from_table(psi)
                values = torch.cat((psi, storage, -k*px, -k*(pz+1.)), dim=1)
            else:
                values = psi
        result.append(values.detach().cpu().double().numpy())
    result = np.concatenate(result)
    if not np.isfinite(result).all():
        raise FloatingPointError("Nonfinite field or derivative in mass reevaluation")
    return result


def gauss_intervals(lo, hi, order):
    q, w = np.polynomial.legendre.leggauss(order)
    lo, hi = np.asarray(lo), np.asarray(hi)
    x = lo[:, None] + (hi-lo)[:, None] * (q+1.)/2.
    ww = (hi-lo)[:, None] * w/2.
    return x, ww


def split_roots(m, model, x0, z0, x1, z1, t, v, probes):
    """Find all sampled sign-change brackets of psi - each pressure-head cut.

    Each row describes a straight line segment, parameterized by u in [0,1].
    No monotonicity assumption is made. Probe refinement is part of quadrature QA.
    """
    u = np.linspace(0., 1., probes+1)
    xx = x0[:, None] + (x1-x0)[:, None]*u
    zz = z0[:, None] + (z1-z0)[:, None]*u
    pp = field(m, model, xx.ravel(), zz.ravel(), t, v).reshape(len(x0), -1)
    rlo, rhi, rr, targets = [], [], [], []
    for target in PSI_CUTS:
        a, b = pp[:, :-1]-target, pp[:, 1:]-target
        ii, jj = np.where(((a < 0.) & (b >= 0.)) | ((a >= 0.) & (b < 0.)))
        rr.extend(ii.tolist()); rlo.extend(u[jj].tolist()); rhi.extend(u[jj+1].tolist())
        targets.extend([float(target)]*len(ii))
    rows = np.asarray(rr, dtype=int)
    lo, hi = np.asarray(rlo), np.asarray(rhi)
    targets = np.asarray(targets)
    if len(rows):
        flo = field(m, model, x0[rows]+(x1-x0)[rows]*lo,
                    z0[rows]+(z1-z0)[rows]*lo, t, v).ravel()-targets
        # Pressure-head cuts need sub-millimetre localization, not altered fields.
        for _ in range(17):
            mid = (lo+hi)/2.
            fm = field(m, model, x0[rows]+(x1-x0)[rows]*mid,
                       z0[rows]+(z1-z0)[rows]*mid, t, v).ravel()-targets
            same = (fm >= 0.) == (flo >= 0.)
            lo = np.where(same, mid, lo)
            hi = np.where(same, hi, mid)
            flo = np.where(same, fm, flo)
    per_line = [[] for _ in x0]
    for row, root in zip(rows, (lo+hi)/2.):
        per_line[row].append(float(root))
    return per_line


def piecewise_line_rule(roots, order, base_breaks):
    index, low, high = [], [], []
    for i, vals in enumerate(roots):
        cuts = np.unique(np.clip(np.array([*base_breaks, *vals]), 0., 1.))
        a, b = cuts[:-1], cuts[1:]
        keep = (b-a) > 1e-10
        a, b = a[keep], b[keep]
        index.extend([i]*len(a)); low.extend(a); high.extend(b)
    xx, ww = gauss_intervals(np.array(low), np.array(high), order)
    return np.repeat(np.array(index, int), order), xx.ravel(), ww.ravel()


def spatial_budget(m, model, t, v, order=8, probes=32):
    """Constitutive-interface-aware tensor quadrature; evaluate all four boundaries."""
    xq, wx = gauss_intervals(X_BREAKS[:-1], X_BREAKS[1:], order)
    xq, wx = xq.ravel(), wx.ravel()
    bed = float(m.Z0_BED) + float(m.tan_theta)*xq
    top = np.full_like(bed, float(m.Z_TOP))
    roots = split_roots(m, model, xq, bed, xq, top, t, v, probes)
    ii, u, w = piecewise_line_rule(roots, order, np.linspace(0., 1., 9))
    zq = bed[ii] + (top-bed)[ii]*u
    vv = field(m, model, xq[ii], zq, t, v, gradients=True)
    weights = w*(top-bed)[ii]*wx[ii]
    sd = float(np.dot(weights, vv[:, 1]))
    L, z0, zt, slope = float(m.DOMAIN_L), float(m.Z0_BED), float(m.Z_TOP), float(m.tan_theta)
    starts = np.array([[0.,z0],[L,z0+slope*L],[0.,zt],[0.,z0]])
    ends = np.array([[0.,zt],[L,zt],[L,zt],[L,z0+slope*L]])
    d = ends-starts
    lengths = np.sqrt((d*d).sum(axis=1))
    normals = np.array([[-1.,0.],[1.,0.],[0.,1.],
                        [slope/math.sqrt(1.+slope*slope), -1./math.sqrt(1.+slope*slope)]])
    roots = split_roots(m, model, starts[:,0], starts[:,1], ends[:,0], ends[:,1], t, v, probes*2)
    qs = []
    for k in range(4):
        base = X_BREAKS/L if k >= 2 else np.linspace(0.,1.,17)
        _, ub, wb = piecewise_line_rule([roots[k]], order, base)
        xy = starts[k] + ub[:,None]*d[k]
        val = field(m, model, xy[:,0], xy[:,1], t, v, gradients=True)
        qn = val[:,2]*normals[k,0] + val[:,3]*normals[k,1]
        qs.append(float(np.dot(wb*lengths[k], qn)))
    terms = np.array([sd,*qs])
    return {'t_days':float(t), 'storage_rate_m2_d':sd,
            **{f'Q_{k}_m2_d':q for k,q in zip(('left','right','top','bed'),qs)},
            'residual_m2_d':float(terms.sum()),
            'absolute_terms_m2_d':float(abs(terms).sum()),
            'interior_points':int(len(weights)), 'spatial_order':order, 'root_probes':probes}


def cumulative(rows):
    rows = sorted(rows, key=lambda r:r['t_days'])
    t = np.array([r['t_days'] for r in rows])
    if len(t)<2 or t[0]!=0. or np.any(np.diff(t)<0.):
        raise ValueError('Cumulative budget must start at t=0 with nondecreasing times')
    keys = ['storage_rate_m2_d', 'Q_left_m2_d', 'Q_right_m2_d', 'Q_top_m2_d', 'Q_bed_m2_d']
    terms = np.array([[r[k] for k in keys] for r in rows])
    resid = terms.sum(axis=1)
    integral = np.trapezoid if hasattr(np,'trapezoid') else np.trapz
    numerator = float(integral(abs(resid),t))
    denominator = float(integral(abs(terms).sum(axis=1),t))
    signed = float(integral(resid,t))
    if denominator <= 1e-12:
        mb = 0. if numerator <= 1e-12 else None
    else:
        mb = numerator/denominator
    return {'start_day':float(t[0]), 'end_day':float(t[-1]), 'n_times':len(t),
            'Mass_balance_dimensionless':mb,
            'Mass_balance_percent':None if mb is None else 100.*mb,
            'absolute_cumulative_net_imbalance_m2':abs(signed),
            'cumulative_absolute_instantaneous_residual_m2':numerator,
            'cumulative_absolute_terms_m2':denominator,
            'signed_cumulative_imbalance_m2':signed,
            **{f'integral_{key.replace("_m2_d","")}_m2':float(integral(terms[:,i],t))
               for i,key in enumerate(keys)}}
