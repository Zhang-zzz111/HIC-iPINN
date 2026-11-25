"""Read-only reevaluation of saved gates using the revised manuscript budget metric.

The user explicitly selected unchanged training constitutive laws on 2026-11-09.
No neural weights, training source, old results, or manuscript are modified.
Outputs are written only into mass_balance_manuscript_20261109.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics
import time
import traceback
from types import SimpleNamespace
from zipfile import ZipFile
import xml.etree.ElementTree as ET

import numpy as np
import torch
import run_sensitivity as study

ROOT = Path(__file__).resolve().parent
OUT = study.OUTPUT / "mass_balance_cumulative"
SPEEDS = (.8, 2.7, 4.5, 4.7)
PAPER_DAYS = {.8: 37., 2.7: 11., 4.5: 7., 4.7: 6.}
# Bracket the narrow constitutive transitions in pressure-head coordinates.
PSI_CUTS = np.array([-80., -40., -20., -10., -4., -2., -1., -.5,
                     -.2, -.05, 0., .05, .2, .5, 1., 2., 4., 10., 20., 40., 80.])
X_BREAKS = np.array([0., 1., 2., 4., 8., 16., 32., 64., 128., 200.,
                     272., 336., 368., 384., 392., 396., 398., 399., 400.])
BATCH = 16384


def save(path, data):
    study.save_json(path, data)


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


def trial_folder(run_id):
    trained = study.RUNS / run_id
    return trained if (trained / 'checkpoints/best_route1.pt').is_file() else ROOT / 'runs' / run_id


def load_model(run_id):
    run = trial_folder(run_id)
    ck = torch.load(run / 'checkpoints/best_route1.pt', map_location='cpu', weights_only=False)
    conf = json.loads((run / 'config.json').read_text(encoding='utf-8'))
    m, _ = study.load_source(conf['direction'])
    if conf['source_sha256'] != study.sha(ROOT/'sources'/f'hic_{conf["direction"]}.py'):
        raise RuntimeError('Training source differs from checkpoint provenance')
    if conf['steady_sha256'] != study.sha(m.STEADY_CKPT_PATH):
        raise RuntimeError('Initial-field weights differ from checkpoint provenance')
    study.install_switch(m,conf['switch'],conf['alpha'])
    m.T_MAX = 30.0
    model=m.PINN_SpaceTime(t1=m.T_MAX).to(m.device)
    model.load_state_dict(ck['model_state'],strict=True)
    model.eval()
    for p in model.parameters():p.requires_grad_(False)
    m.STEADY_IC_MODEL.eval()
    for p in m.STEADY_IC_MODEL.parameters():p.requires_grad_(False)
    return m,model,conf


def verify():
    # Test both absolute-after-integral and integral-of-absolute conventions.
    rows=[]
    for t,r in [(0.,1.),(1.,-1.),(2.,1.)]:
        rows.append({'t_days':t,'storage_rate_m2_d':r,'Q_left_m2_d':2.,
                     'Q_right_m2_d':-2.,'Q_top_m2_d':0.,'Q_bed_m2_d':0.})
    ans=cumulative(rows)
    assert ans['absolute_cumulative_net_imbalance_m2']==0.
    assert abs(ans['Mass_balance_dimensionless']-.2)<1e-12
    # An unequal denominator makes mean instantaneous ratios incorrect.
    rr=[dict(rows[0]),dict(rows[1])]
    rr[0].update(storage_rate_m2_d=1.,Q_left_m2_d=0.,Q_right_m2_d=0.)
    rr[1].update(storage_rate_m2_d=1.,Q_left_m2_d=49.,Q_right_m2_d=-49.)
    assert abs(cumulative(rr)['Mass_balance_dimensionless']-.02)<1e-12
    m=SimpleNamespace(DOMAIN_L=400.,Z_TOP=220.,Z0_BED=120.,
                      tan_theta=math.tan(math.radians(2.3)),device=torch.device('cuda'),
                      K_from_table=torch.ones_like,
                      vg_storage_M=lambda p:2.*torch.ones_like(p))
    plane=lambda x,z,t,v:x+2*z+3*t
    exact=6.*400.*(100.-.5*m.tan_theta*400.)
    plane_result=spatial_budget(m,plane,1.,2.7,4,32)
    assert abs(plane_result['storage_rate_m2_d']-exact)<1e-6
    assert abs(sum(plane_result[f'Q_{b}_m2_d'] for b in ['left','right','top','bed']))<1e-8
    hydro=lambda x,z,t,v:-z+0*x+0*t
    hydro_result=spatial_budget(m,hydro,1.,2.7,4,32)
    assert hydro_result['residual_m2_d']==0.
    save(OUT/'formula_verification.json',{'passed':True,'time':study.now(),
            'cancellation_test':ans,'ratio_of_time_integrals_test':cumulative(rr),
            'manufactured_linear_field':plane_result,'hydrostatic_field':hydro_result})
    print('[VERIFIED] Time integral conventions and normalization',flush=True)


def record_basis():
    save(OUT/'calculation_basis.json', {
        'evaluation': 'Complete 30 m water-level change for each gating case',
        'numerator': 'Time integral of the absolute instantaneous storage-plus-outflow residual',
        'denominator': 'Time integral of the absolute storage-change rate plus the four absolute boundary discharges',
        'outflow_sign': 'positive', 'time_integration': 'trapezoidal'})


def pilot(run_id):
    m,model,c=load_model(run_id)
    v=2.7 if c['direction']=='rise' else -2.7
    allrows=[]
    for s in [.03,.25,1.]:
        t=30./abs(v)*s
        for order,probes in [(4,32),(8,32),(12,64)]:
            tic=time.perf_counter();r=spatial_budget(m,model,t,v,order,probes)
            r.update(v=v,s=s,elapsed_seconds=time.perf_counter()-tic)
            allrows.append(r)
            print(json.dumps(r,ensure_ascii=False),flush=True)
    save(OUT/'pilots'/f'{run_id}.json',allrows)


def case_eval(m,model,conf,run_id,speed):
    v=speed if conf['direction']=='rise' else -speed
    end=30./speed
    case_dir=OUT/'runs'/run_id/f'v_{speed:.1f}'
    case_dir.mkdir(parents=True,exist_ok=True)
    cache_path=case_dir/'instantaneous_cache.json'
    cache=json.loads(cache_path.read_text(encoding='utf-8')) if cache_path.exists() else {}
    fresh=0
    def point(t,order=12,probes=64):
        nonlocal fresh
        key=f'{t:.12g}|{order}|{probes}'
        if key not in cache:
            cache[key]=spatial_budget(m,model,t,v,order,probes)
            fresh+=1
            if fresh%16==0:
                save(cache_path,cache)
                save(OUT/'status.json',{'status':'running','run_id':run_id,'speed':speed,
                     'cached_time_and_rule_evaluations':len(cache),'updated_at':study.now()})
        return cache[key]

    # Check quadrature on every scenario/model, including rapid early evolution.
    diagnostics=[]
    for s in [0.,.01,.03,.1,.25,.5,.75,1.]:
        a=point(s*end,8,32); b=point(s*end,12,64)
        scale=max(b['absolute_terms_m2_d'],1e-9)
        dif=max(abs(a[k]-b[k]) for k in ['storage_rate_m2_d','Q_left_m2_d',
             'Q_right_m2_d','Q_top_m2_d','Q_bed_m2_d'])/scale
        diagnostics.append({'s':s,'low_order':8,'high_order':12,
                            'max_term_difference_over_budget_scale':dif})
    order=12;probes=64
    if max(d['max_term_difference_over_budget_scale'] for d in diagnostics)>1e-3:
        high_checks=[]
        for s in [0.,.01,.03,.1,.25,.5,.75,1.]:
            a=point(s*end,12,64);b=point(s*end,20,128)
            dif=max(abs(a[k]-b[k]) for k in ['storage_rate_m2_d','Q_left_m2_d',
                 'Q_right_m2_d','Q_top_m2_d','Q_bed_m2_d'])/max(b['absolute_terms_m2_d'],1e-9)
            high_checks.append({'s':s,'low_order':12,'high_order':20,
                                'max_term_difference_over_budget_scale':dif})
        diagnostics+=high_checks
        order=20;probes=128
    spatial_ok=max(d['max_term_difference_over_budget_scale'] for d in diagnostics
                   if d['high_order']==order)<=1e-3

    def curve(n,horizon):
        # A common base timeline keeps the old study horizon and manuscript
        # endpoint results comparable. Exact requested endpoints are included.
        tt=[float(x) for x in np.linspace(0.,end,n+1) if x<horizon-1e-10]
        if horizon<=end:
            tt.append(float(horizon))
            rows=[point(t,order,probes) for t in tt]
        else:
            tt.append(float(end))
            rows=[point(t,order,probes) for t in tt]
            # Network input and gate are clamped at t/T_end=1. The left and
            # right derivative limits are retained as duplicate zero-width
            # time entries, avoiding a spurious trapezoidal storage tail.
            post=dict(point(end+max(1e-4,end*1e-5),order,probes))
            post['t_days']=float(end)
            rows.extend([post,point(float(horizon),order,probes)])
        return rows

    histories=[];old=None;time_ok=False
    for n in [32,64,128,256,512]:
        primary=cumulative(curve(n,end))
        paper=cumulative(curve(n,PAPER_DAYS[speed]))
        rec={'intervals_to_30m':n,'sensitivity_30m':primary,'manuscript_endpoint':paper}
        if old is not None:
            errs=[]
            for label in ['sensitivity_30m','manuscript_endpoint']:
                a,b=old[label],rec[label]
                scale=max(b['cumulative_absolute_terms_m2'],1e-9)
                diff=abs(b['Mass_balance_dimensionless']-a['Mass_balance_dimensionless'])
                num_diff=abs(b['cumulative_absolute_instantaneous_residual_m2']-
                             a['cumulative_absolute_instantaneous_residual_m2'])/scale
                den_diff=abs(b['cumulative_absolute_terms_m2']-
                             a['cumulative_absolute_terms_m2'])/scale
                net_diff=abs(b['signed_cumulative_imbalance_m2']-
                             a['signed_cumulative_imbalance_m2'])/scale
                rec[label+'_refinement']={'ratio_absolute_difference':diff,
                    'numerator_difference_over_denominator':num_diff,
                    'denominator_relative_difference':den_diff,
                    'signed_net_difference_over_denominator':net_diff}
                errs.extend([diff,num_diff,den_diff,net_diff])
            time_ok=max(errs)<=5e-4
        histories.append(rec)
        save(case_dir/'convergence.json',{'space_checks':diagnostics,'time_refinements':histories})
        save(cache_path,cache)
        print(f'[CASE] {run_id} v={v:g} N={n} MB30={primary["Mass_balance_dimensionless"]:.6f} '
              f'MBpaper={paper["Mass_balance_dimensionless"]:.6f} time_ok={time_ok} '
              f'space_order={order} space_ok={spatial_ok}',flush=True)
        if time_ok:break
        old=rec
    final={'run_id':run_id,'direction':conf['direction'],'switch':conf['switch'],
           'alpha':conf['alpha'],'seed':conf['seed'],'v':v,
           'spatial_order':order,'root_probes':probes,'spatial_checks_passed':spatial_ok,
           'time_refinement_passed':time_ok,'time_intervals_to_30m':n,
           'sensitivity_30m':primary,'manuscript_endpoint':paper,
           'last_time_refinement':{k:val for k,val in rec.items() if k.endswith('_refinement')},
           'manuscript_day7_model_clamp_warning':bool(speed==4.5),
           'finished_at':study.now()}
    save(case_dir/'final_result.json',final)
    save(case_dir/'sensitivity_30m_time_history.json',curve(n,end))
    save(case_dir/'manuscript_endpoint_time_history.json',curve(n,PAPER_DAYS[speed]))
    return final


def summarize():
    results=[json.loads(p.read_text(encoding='utf-8'))
             for p in (OUT/'runs').glob('*/v_*/final_result.json')]
    per_run=[]
    for rid in sorted({r['run_id'] for r in results}):
        group=[r for r in results if r['run_id']==rid]
        if len(group)!=4:continue
        head={k:group[0][k] for k in ['run_id','direction','switch','alpha','seed']}
        for horizon in ['sensitivity_30m','manuscript_endpoint']:
            head[horizon+'_mean_dimensionless']=statistics.mean(
                r[horizon]['Mass_balance_dimensionless'] for r in group)
        head['all_space_time_checks_passed']=all(
            r['spatial_checks_passed'] and r['time_refinement_passed'] for r in group)
        per_run.append(head)
    summary=[]
    for direction in ['rise','drawdown']:
        for kind,alpha in study.VARIANTS:
            group=[r for r in per_run if r['direction']==direction and r['switch']==kind and r['alpha']==alpha]
            if not group:continue
            row={'direction':direction,'switch':kind,'alpha':alpha,'n_completed':len(group)}
            for h in ['sensitivity_30m','manuscript_endpoint']:
                vals=[r[h+'_mean_dimensionless'] for r in group]
                row[h+'_mean']=statistics.mean(vals)
                row[h+'_sample_std']=statistics.stdev(vals) if len(vals)>1 else None
            row['all_checks_passed']=all(r['all_space_time_checks_passed'] for r in group)
            summary.append(row)
    save(OUT/'per_case_results.json',results)
    save(OUT/'per_run_results.json',per_run)
    save(OUT/'summary_mean_sample_std.json',summary)
    return results,per_run,summary


def worker(run_id):
    tic=time.perf_counter()
    m,model,conf=load_model(run_id)
    weight_file=trial_folder(run_id)/'checkpoints/best_route1.pt'
    weight_hash=study.sha(weight_file)
    source_hash=study.sha(ROOT/'sources'/f'hic_{conf["direction"]}.py')
    for speed in SPEEDS:
        target=OUT/'runs'/run_id/f'v_{speed:.1f}'/'final_result.json'
        if target.exists():
            existing=json.loads(target.read_text(encoding='utf-8'))
            hist=json.loads((target.parent/'convergence.json').read_text(encoding='utf-8'))['time_refinements']
            net_difference=max(abs(hist[-1][h]['signed_cumulative_imbalance_m2']-
                                  hist[-2][h]['signed_cumulative_imbalance_m2']) /
                               max(hist[-1][h]['cumulative_absolute_terms_m2'],1e-9)
                               for h in ['sensitivity_30m','manuscript_endpoint'])
            if existing['spatial_checks_passed'] and existing['time_refinement_passed'] and net_difference<=5e-4:
                continue
        case_eval(m,model,conf,run_id,speed)
        summarize()
    assert study.sha(weight_file)==weight_hash
    assert study.sha(ROOT/'sources'/f'hic_{conf["direction"]}.py')==source_hash
    save(OUT/'runs'/run_id/'provenance.json',{'weight_sha256':weight_hash,
         'source_sha256':source_hash,'constitutive_policy':'unchanged training functions',
         'elapsed_seconds':time.perf_counter()-tic,'finished_at':study.now()})
    del m,model
    torch.cuda.empty_cache()


def batch():
    started=study.now()
    all_runs=[study.run_id(d,k,a,s) for s in study.SEEDS for k,a in study.VARIANTS
              for d in study.DIRECTIONS]
    for i,rid in enumerate(all_runs):
        print(f'[RUN {i+1}/{len(all_runs)}] {rid}',flush=True)
        save(OUT/'status.json',{'status':'running','run_index':i+1,'run_total':len(all_runs),
             'run_id':rid,'started_at':started,'updated_at':study.now()})
        worker(rid)
    cases,runs,summary=summarize()
    save(OUT/'status.json',{'status':'complete','completed_runs':len(runs),
         'completed_cases':len(cases),'all_checks_passed':all(r['all_checks_passed'] for r in summary),
         'started_at':started,'finished_at':study.now()})
    print(f'[COMPLETE] {len(runs)} model weights; {len(cases)} speed-specific cumulative budgets',flush=True)


def main():
    torch.set_num_threads(4)
    parser=argparse.ArgumentParser()
    parser.add_argument('command',choices=['verify','pilot','worker','batch','summarize'])
    parser.add_argument('--run-id',default='drawdown_exp_alpha0.12_seed2025')
    args=parser.parse_args()
    record_basis();verify()
    if args.command=='pilot':pilot(args.run_id)
    elif args.command=='worker':worker(args.run_id)
    elif args.command=='batch':batch()
    elif args.command=='summarize':summarize()


if __name__=='__main__':
    main()
