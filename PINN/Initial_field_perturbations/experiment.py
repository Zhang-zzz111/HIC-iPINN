"""Paired initial-field sensitivity experiment. Evaluate manuscript endpoints only.

Run with the DL311 environment. Original source files are never edited.
prepare -> audit -> smoke -> reuse_baselines -> launch (four perturbed runs only).
"""
from __future__ import annotations
import argparse
import ast
import copy
import csv
import hashlib
import importlib.util
import inspect
import json
import math
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import time
import traceback
import types
from datetime import datetime

sys.dont_write_bytecode = True
os.environ.setdefault('MPLBACKEND', 'Agg')
os.environ.setdefault('PYTHONIOENCODING', 'utf-8')
for stream in (sys.stdout, sys.stderr):
    if hasattr(stream, 'reconfigure'):
        stream.reconfigure(encoding='utf-8', errors='backslashreplace')
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
PROJECT = Path(r'G:\Software\Pycharm\Project1')
ARCHIVE = Path(r'G:\UBZ\Journal of Hydrology\HIC-iPINN_完整互补残差_20261111')
PACKAGE = ROOT.parent / 'delivery_hic_retained_20261112'
CASES = [(0.8, 37), (2.7, 11), (4.5, 7), (4.7, 6)]
LEVELS = [0.0, 0.025, 0.05]
SOURCES = {
    'drawdown': ARCHIVE / 'sources/corrected/hic.py',
    'rise': PROJECT / '提交版程序/上升/修改vgpinn外推.py',
}
EXPECTED_DOWN = 'c72d2f1bc0852e2122775ed4de64200f1a6193ad59aae86a94e5557d5db1900e'
EXPECTED_INITIAL = {
    'drawdown': 'd278a06266a34e5597f299f448809abdaaf838800ffecb4f513a3bcafe0afd5f',
    'rise': '5366a83bb13e302c068ceb7097ac482b4a0d72294ff027aacf7cfe24dc189da8',
}


def now():
    return datetime.now().astimezone().isoformat(timespec='seconds')


def sha(path):
    return hashlib.file_digest(open(path, 'rb'), 'sha256').hexdigest()


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    os.replace(tmp, path)


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def fingerprint(value):
    h = hashlib.sha256()
    def visit(x):
        if isinstance(x, dict):
            for k in sorted(x, key=str):
                h.update(repr(k).encode()); visit(x[k])
        elif isinstance(x, (tuple, list)):
            h.update(type(x).__name__.encode())
            for y in x: visit(y)
        elif torch.is_tensor(x):
            visit(x.detach().cpu().numpy())
        elif isinstance(x, np.ndarray):
            h.update(str(x.shape).encode()); h.update(str(x.dtype).encode()); h.update(x.tobytes())
        else:
            h.update(repr(x).encode())
    visit(value)
    return h.hexdigest()


def load_module(direction):
    source = ROOT / 'sources' / (direction + '.py')
    spec = importlib.util.spec_from_file_location('initial_sensitivity_' + direction, source)
    m = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = m
    spec.loader.exec_module(m)
    assert sha(m.STEADY_CKPT_PATH) == EXPECTED_INITIAL[direction]
    assert all(not p.requires_grad for p in m.STEADY_IC_MODEL.parameters())
    return m


def rng_state():
    return dict(torch=torch.get_rng_state(), cuda=torch.cuda.get_rng_state_all(),
                numpy=np.random.get_state(), python=random.getstate())


def restore_rng(s):
    torch.set_rng_state(s['torch'])
    torch.cuda.set_rng_state_all(s['cuda'])
    np.random.set_state(s['numpy'])
    random.setstate(s['python'])


def tensor(m, values, grad=False):
    return torch.as_tensor(np.asarray(values), device=m.device, dtype=torch.float32).reshape(-1, 1).requires_grad_(grad)


def prepare():
    assert not (ROOT / 'protocol.json').exists(), 'Prepared protocol already exists; do not silently replace.'
    (ROOT / 'sources').mkdir(parents=True, exist_ok=True)
    (ROOT / 'inputs').mkdir(exist_ok=True)
    assert sha(SOURCES['drawdown']) == EXPECTED_DOWN
    manifest = {}
    for direction, source in SOURCES.items():
        shutil.copy2(source, ROOT / 'sources' / (direction + '.py'))
        m = load_module(direction)
        manifest[direction] = dict(source=str(source), source_sha256=sha(source),
            initial_path=m.STEADY_CKPT_PATH, initial_sha256=sha(m.STEADY_CKPT_PATH))
        shutil.copy2(m.STEADY_CKPT_PATH, ROOT / 'inputs' / (direction + '_initial.pt'))
        if direction == 'drawdown':
            shutil.copy2(ARCHIVE / 'data_cache/hic.pt', ROOT / 'inputs/drawdown_train.pt')
            b = torch.load(ROOT / 'inputs/drawdown_train.pt', map_location='cpu', weights_only=False)
        else:
            tree = ast.parse(source.read_text(encoding='utf-8-sig'))
            main = next(n for n in tree.body if isinstance(n, ast.If) and '__name__' in ast.unparse(n.test))
            prefix = []
            for n in main.body:
                if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'ckpt_dir' for t in n.targets):
                    break
                prefix.append(n)
            else:
                raise RuntimeError('Original preprocessing boundary not found')
            exec(compile(ast.Module(body=prefix, type_ignores=[]), str(source), 'exec'), m.__dict__)
            calls = [n for n in ast.walk(main) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == 'train_spacetime_causal']
            assert len(calls) == 1
            m.ckpt_dir = '__RUN_OUTPUT__'
            kwargs = {k.arg: eval(compile(ast.Expression(k.value), '<original argument>', 'eval'), m.__dict__) for k in calls[0].keywords}
            b = dict(kwargs=kwargs, tmax=float(m.T_MAX), seed=int(m.SEED), rng_after_preprocessing=rng_state(),
                     original_source_sha256=sha(source), initial_sha256=sha(m.STEADY_CKPT_PATH))
            torch.save(b, ROOT / 'inputs/rise_train.pt')
        kwargs = b['kwargs']
        assert kwargs['epochs'] == 30000 and b['seed'] == 2025
        sign = 1 if direction == 'rise' else -1
        assert set(kwargs['preloaded_field_cache']) == {sign * v for v in (1., 2., 3.)}
        assert set(kwargs['preloaded_val_field_cache']) == {sign * v for v in (1.5, 2.5)}
        effective = {k: p.default for k, p in inspect.signature(m.train_spacetime_causal).parameters.items() if p.default is not inspect.Parameter.empty}
        effective.update(kwargs)
        effective['ckpt_dir'] = '__RUN_OUTPUT__'
        manifest[direction]['hyperparameters'] = {k: v for k, v in effective.items() if not k.startswith('preloaded_')}
        manifest[direction]['cache_fingerprints'] = {k: fingerprint(v) for k, v in kwargs.items() if k.startswith('preloaded_')}
        manifest[direction]['training_bundle_sha256'] = sha(ROOT / 'inputs' / (direction + '_train.pt'))
        manifest[direction]['rng_sha256'] = fingerprint(b['rng_after_preprocessing'])
        initial_xlsx = PROJECT / ('提交版程序/上升/上升数据/稳态初始场/压力水头数据.xlsx' if direction == 'rise' else '提交版程序/下降/下降数据/稳态初始场/压力水头数据.xlsx')
        # The original initial output provides a verified common 6601-node reference.
        if not initial_xlsx.exists() and direction == 'drawdown':
            initial_xlsx = PROJECT / '4.4下降/初始浸润场/修改左侧定水头Steady_Predict_Result.xlsx'
        import pandas as pd
        df = pd.read_excel(initial_xlsx)
        col = next(c for c in df.columns if str(c).strip().lower() in ('pressure_head', 'pressure head'))
        x, z, true = (df[c].to_numpy(dtype=float) for c in ('x_m', 'y_m', col))
        assert len(x) == 6601
        with torch.no_grad():
            base = m.STEADY_IC_MODEL(tensor(m, x), tensor(m, z)).cpu().numpy().ravel()
        np.savez_compressed(ROOT / 'inputs' / (direction + '_initial_grid.npz'), x=x, z=z, true=true, base=base)
        manifest[direction]['initial_reference'] = dict(path=str(initial_xlsx), sha256=sha(initial_xlsx),
            RMSE_m=float(np.sqrt(np.mean((base - true)**2))))
        refs = []
        down = torch.load(ARCHIVE / 'evaluation/inputs/drawdown.pt', map_location='cpu', weights_only=False) if direction == 'drawdown' else None
        for rate, day in CASES:
            if direction == 'drawdown':
                if rate == 4.5:
                    with np.load(PACKAGE / 'data/day7_reference.npz') as f:
                        x, z, y, xr, zr = [f[k].copy().ravel() for k in ('x', 'z', 'psi', 'xr', 'zr')]
                    src = PACKAGE / 'data/day7_reference.npz'
                    provenance = dict(path=str(src), sha256=sha(src))
                else:
                    x, z, y = [np.asarray(a).ravel() for a in down['test'][-rate][day][:3]]
                    xr, zr = down['test_phreatic'][-rate][day]
                    src = ARCHIVE / 'evaluation/inputs/drawdown.pt'
                    provenance = dict(path=str(src), sha256=sha(src), rate=-rate, day=day)
            else:
                data_root = PROJECT / '提交版程序/上升/上升数据/瞬态渗流场'
                branch = '外推距离数据' if rate == 4.5 else '预测数据'
                pressure = data_root / branch / '压力水头数据' / f'库水位上升{rate:g}md' / f'Day{day}.xlsx'
                line = data_root / branch / '浸润线数据' / (f'库水位上升{rate:g}md.csv' if rate == 4.5 else f'上升{rate:g}.csv')
                x, z, y = [np.asarray(a).ravel() for a in m.build_field_cache_from_excels(str(pressure))[day][:3]]
                xr, zr = m.build_phreatic_cache_from_table(str(line))[day]
                provenance = dict(pressure=str(pressure), pressure_sha256=sha(pressure), line=str(line), line_sha256=sha(line))
            assert len(x) == len(z) == len(y) == 6601
            assert all(np.isfinite(a).all() for a in (x, z, y, xr, zr))
            ref = ROOT / 'inputs' / f'{direction}_v{rate:g}_d{day}.npz'
            np.savez_compressed(ref, x=x, z=z, psi=y, xr=xr, zr=zr)
            refs.append(dict(rate_m_d=sign*rate, day=day, file=ref.name, sha256=sha(ref), provenance=provenance))
        manifest[direction]['evaluation_references'] = refs
        manifest[direction]['initial_grid_sha256'] = sha(ROOT / 'inputs' / (direction + '_initial_grid.npz'))
        del m, b, kwargs
        torch.cuda.empty_cache()
    extrap = PACKAGE / 'sources/extrapolation_source.py'
    shutil.copy2(extrap, ROOT / 'sources/drawdown_extrapolation.py')
    manifest['drawdown']['extrapolation_sha256'] = sha(extrap)
    save(ROOT / 'protocol.json', dict(prepared_at=now(), cases=CASES, levels=LEVELS, train_seed=2025, noise_seed=20261112,
        evaluation_scope='Exactly four manuscript rate/day pairs per direction; initial time only input QA. Original training validation remains unchanged.',
        noise_definition='Fixed smooth nine-mode random field, boundary value and first derivatives zero; discrete unweighted L2(delta)/L2(learned initial)=level on original 6601 nodes.',
        pairing='Fresh 30000 epochs per arm; same preprocessing RNG, initial network, original labels, hyperparameters and validation selection. Adaptive RAR/ReLoBRaLo rules unchanged; their realized states may respond to the perturbation.',
        limitations='One paired training seed and one spatial-noise realization; sensitivity experiment, not a statistical confidence interval or a time-decay curve.',
        models=manifest))
    print('[PREPARED] Only manuscript endpoints frozen.', flush=True)


class PerturbedInitial(torch.nn.Module):
    def __init__(self, base, m, level, grid):
        super().__init__()
        self.base = base
        self.level = float(level)
        self.bed0, self.slope = float(m.Z0_BED), float(m.tan_theta)
        self.length, self.top = float(m.DOMAIN_L), float(m.Z_TOP)
        coeff = np.random.default_rng(20261112).normal(size=9)
        self.register_buffer('coeff', torch.tensor(coeff, device=m.device, dtype=torch.float32))
        self.center, self.amplitude = 0., 0.
        x, z = tensor(m, grid['x']), tensor(m, grid['z'])
        with torch.no_grad():
            envelope, raw = self.parts(x, z)
            self.center = float((envelope * raw).sum().double() / envelope.sum().double())
            shape = envelope * (raw - self.center)
            rms_base = float(np.sqrt(np.mean(grid['base'].astype(float)**2)))
            rms_shape = float(torch.sqrt(shape.double().square().mean()))
            self.amplitude = self.level * rms_base / rms_shape
        for p in self.parameters():
            p.requires_grad_(False)

    def parts(self, x, z):
        bed = self.bed0 + self.slope*x
        eta = (z-bed)/(self.top-bed)
        envelope = (1-torch.exp(-(x/10.)**2))*(1-torch.exp(-((self.length-x)/10.)**2))
        envelope = envelope*(1-torch.exp(-((z-bed)/5.)**2))*(1-torch.exp(-((self.top-z)/5.)**2))
        raw = sum(self.coeff[i*3+j]*torch.cos(i*math.pi*x/self.length)*torch.cos(j*math.pi*eta) for i in range(3) for j in range(3))
        return envelope, raw

    def perturbation(self, x, z):
        envelope, raw = self.parts(x, z)
        return self.amplitude*envelope*(raw-self.center)

    def forward(self, x, z):
        if self.level == 0:
            return self.base(x,z)
        return self.base(x,z)+self.perturbation(x,z)


def setup(direction, level):
    protocol = read(ROOT / 'protocol.json')['models'][direction]
    assert sha(ROOT / 'sources' / (direction + '.py')) == protocol['source_sha256']
    bundle_path = ROOT / 'inputs' / (direction + '_train.pt')
    assert sha(bundle_path) == protocol['training_bundle_sha256']
    grid_path = ROOT / 'inputs' / (direction + '_initial_grid.npz')
    assert sha(grid_path) == protocol['initial_grid_sha256']
    m = load_module(direction)
    bundle = torch.load(bundle_path, map_location='cpu', weights_only=False)
    m.T_MAX = float(bundle['tmax'])
    with np.load(grid_path) as f:
        grid = {k: f[k].copy() for k in f.files}
    m.STEADY_IC_MODEL = PerturbedInitial(m.STEADY_IC_MODEL, m, level, grid)
    return m, bundle, grid


def normalized_nonboundary(path):
    class Strip(ast.NodeTransformer):
        def visit_FunctionDef(self, node):
            if node.name == 'loss_left_seepage_face': return None
            return self.generic_visit(node)
        def visit_Assign(self, node):
            if any(isinstance(t, ast.Name) and t.id in ('STEADY_CKPT_PATH','OUTPUT_ROOT_DIR') for t in node.targets):
                node.value=ast.Constant('<path>')
            return self.generic_visit(node)
    return ast.dump(Strip().visit(ast.parse(path.read_text(encoding='utf-8-sig'))), include_attributes=False)


def audit():
    assert normalized_nonboundary(ARCHIVE/'sources/original/hic.py') == normalized_nonboundary(ROOT/'sources/drawdown.py')
    report = dict(checked_at=now(), drawdown_nonboundary_code_identical=True, cases=CASES, arms=[])
    for direction in ('drawdown', 'rise'):
        deltas = []
        for level in LEVELS:
            m,b,g = setup(direction,level)
            initial = m.STEADY_IC_MODEL
            x,z = tensor(m,g['x']),tensor(m,g['z'])
            with torch.no_grad():
                predicted = initial(x,z).cpu().numpy().ravel()
                delta = initial.perturbation(x,z).cpu().numpy().ravel()
            rms = float(np.sqrt(np.mean(delta.astype(float)**2)))
            ratio = rms/float(np.sqrt(np.mean(g['base'].astype(float)**2)))
            assert abs(ratio-level)<2e-7
            assert np.max(np.abs(predicted-g['base']-delta))<2e-5
            assert not any(p.requires_grad for p in initial.parameters())
            xb = np.linspace(0,400,81)
            zb = float(m.Z0_BED)+float(m.tan_theta)*xb
            xx = np.concatenate((np.zeros(81),np.full(81,400.),xb,xb))
            zz = np.concatenate((np.linspace(zb[0],220,81),np.linspace(zb[-1],220,81),zb,np.full(81,220.)))
            bx = tensor(m,xx,True)
            # Compute exact torch geometry, avoiding a double-to-float boundary offset.
            bz = tensor(m,zz,True)
            with torch.no_grad(): bz[162:243].copy_(m.z_bed(bx[162:243]))
            d = initial.perturbation(bx,bz)
            dx,dz=torch.autograd.grad(d.sum(),(bx,bz),create_graph=True)
            boundary_max=max(float(a.abs().max()) for a in (d,dx,dz))
            assert boundary_max<1e-6,boundary_max
            restore_rng(b['rng_after_preprocessing'])
            model=m.PINN_SpaceTime(width=128,depth=6,t0=0.,t1=m.T_MAX,g_mode='exp',g_tau=1.,zero_init_last=True).to(m.device)
            init_hash=fingerprint(model.state_dict())
            with torch.no_grad():
                t0err=float((model(x,z,torch.zeros_like(x),torch.ones_like(x)*(1 if direction=='rise' else -1))-initial(x,z)).abs().max())
            assert t0err==0.
            # Exercise derivatives needed by the original PDE, including noise curvature.
            qx=tensor(m,np.linspace(1,399,48),True)
            qz=(m.z_bed(qx).detach()+20.).requires_grad_(True)
            qt=torch.ones_like(qx).requires_grad_(True)
            qv=torch.ones_like(qx)*(1 if direction=='rise' else -1)
            residual=m.pde_residual(model,qx,qz,qt,qv)
            assert torch.isfinite(residual).all()
            residual.square().mean().backward()
            assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
            if level==0:
                with torch.no_grad(): assert torch.equal(initial(x,z),initial.base(x,z))
            row=dict(direction=direction,level=level,realized_relative_L2=ratio,noise_RMSE_m=rms,
                     initial_RMSE_vs_reference_m=float(np.sqrt(np.mean((predicted-g['true'])**2))),
                     boundary_value_and_gradient_max=boundary_max,t0_hard_IC_max_m=t0err,
                     trainable_initial_parameters=0,initial_network_sha256=init_hash,
                     noise_coefficients=initial.coeff.cpu().tolist(),noise_center=initial.center,noise_amplitude=initial.amplitude,
                     pde_derivatives_finite=True)
            report['arms'].append(row)
            deltas.append(delta)
            del model,m,b
            torch.cuda.empty_cache()
        assert np.array_equal(deltas[2],2*deltas[1])
        rows=[r for r in report['arms'] if r['direction']==direction]
        assert len({r['initial_network_sha256'] for r in rows})==1
    report['all_checks_passed']=True
    save(ROOT/'audit.json',report)
    print('[AUDIT PASS]',json.dumps(report,ensure_ascii=False),flush=True)


def tag(direction,level):
    return f'{direction}_p{level*100:g}_seed2025'


def install_down_extrapolation(m,model):
    source=ROOT/'sources/drawdown_extrapolation.py'
    assert sha(source)==read(ROOT/'protocol.json')['models']['drawdown']['extrapolation_sha256']
    tree=ast.parse(source.read_text(encoding='utf-8-sig'))
    h=copy.deepcopy(next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='Hres_of_t_v'))
    cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='PINN_SpaceTime')
    fn=copy.deepcopy(next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='forward'))
    fn.name='endpoint_extrapolation_forward'
    ns=dict(m.__dict__)
    ns['H_EXTRAP_DH']=36.
    exec(compile(ast.fix_missing_locations(ast.Module(body=[h,fn],type_ignores=[])),str(source),'exec'),ns)
    old=(model.forward,m.Hres_of_t_v)
    model.forward=types.MethodType(ns[fn.name],model)
    m.Hres_of_t_v=ns['Hres_of_t_v']
    return old


def evaluate(m,model,direction,level,out,compare=True):
    rows=[]
    for ref in read(ROOT/'protocol.json')['models'][direction]['evaluation_references']:
        file=ROOT/'inputs'/ref['file']
        assert sha(file)==ref['sha256']
        with np.load(file) as f: a={k:f[k].copy() for k in f.files}
        rate,day=ref['rate_m_d'],ref['day']
        old=install_down_extrapolation(m,model) if direction=='drawdown' and abs(rate)==4.5 else None
        with torch.no_grad():
            x,z=tensor(m,a['x']),tensor(m,a['z'])
            pred=model(x,z,torch.full_like(x,float(day)),torch.full_like(x,float(rate))).cpu().numpy().ravel()
        xp,zp=m.predict_phreatic_line(model,t_val=float(day),v_val=float(rate),nx=201,nz=401,method='scan',anchor_endpoints=False)
        metrics=m._safe_line_metrics(xp,zp,a['xr'],a['zr'])
        assert np.isfinite(pred).all() and math.isfinite(float(metrics['rmse']))
        error=pred-a['psi'].ravel()
        name=f'v{abs(rate):g}_d{day}.npz'
        row=dict(direction=direction,perturbation_percent=100*level,rate_m_d=rate,day=day,
                 pressure_MAE_m=float(np.mean(abs(error))),pressure_RMSE_m=float(np.sqrt(np.mean(error**2))),
                 pressure_MaxAE_m=float(np.max(abs(error))),phreatic_MAE_m=float(metrics['mae']),
                 phreatic_RMSE_m=float(metrics['rmse']),phreatic_MaxAE_m=float(metrics['max_abs']))
        if level and compare:
            with np.load(ROOT/'runs'/tag(direction,0.)/name) as f: baseline=f['pred']
            difference=pred-baseline
            noise_rms=next(r['noise_RMSE_m'] for r in read(ROOT/'audit.json')['arms'] if r['direction']==direction and r['level']==level)
            row['prediction_change_RMSE_m']=float(np.sqrt(np.mean(difference.astype(float)**2)))
            row['absolute_RMSE_gain']=row['prediction_change_RMSE_m']/noise_rms
        else:
            row['prediction_change_RMSE_m']=0. if not level else None
            row['absolute_RMSE_gain']=None
        np.savez_compressed(out/name,x=a['x'],z=a['z'],reference=a['psi'],pred=pred,line_x=xp,line_z=zp)
        rows.append(row)
        if old is not None: model.forward,m.Hres_of_t_v=old
    assert len(rows)==4
    save(out/'evaluation.json',rows)
    return rows


def worker(direction,level,smoke=False):
    assert read(ROOT/'audit.json')['all_checks_passed']
    assert smoke or level > 0, 'Reuse existing 0% weights; baseline retraining is disabled.'
    out=ROOT/('smoke' if smoke else 'runs')/tag(direction,level)
    assert not (out/'completed.json').exists(), 'Completed run must not be overwritten.'
    out.mkdir(parents=True,exist_ok=smoke)
    m,b,grid=setup(direction,level)
    kwargs=dict(b['kwargs'])
    kwargs['ckpt_dir']=str(out/'checkpoints')
    if smoke:
        kwargs['epochs']=2
        kwargs['best_eval_every']=1
    frozen=fingerprint({k:v for k,v in kwargs.items() if k!='ckpt_dir'})
    if not smoke:
        assert frozen==fingerprint({k:v for k,v in b['kwargs'].items() if k!='ckpt_dir'})
    save(out/'run.json',dict(started_at=now(),direction=direction,level=level,smoke_only=smoke,
        epochs=kwargs['epochs'],training_arguments_sha256=frozen,source_sha256=sha(ROOT/'sources'/(direction+'.py')),
        noise_seed=20261112,train_seed=2025,script_sha256=sha(__file__)))
    restore_rng(b['rng_after_preprocessing'])
    start=time.perf_counter()
    model,_=m.train_spacetime_causal(**kwargs)
    torch.cuda.synchronize()
    if smoke:
        # Original selection intentionally starts only after the time curriculum.
        # Two-step QA therefore checks the current state, without changing that rule.
        ck=dict(model_state=model.state_dict(),epoch=kwargs['epochs'],score=None)
        torch.save(ck,out/'smoke_final.pt')
    else:
        ck=torch.load(out/'checkpoints/best_route1.pt',map_location='cpu',weights_only=False)
    assert all(torch.isfinite(v).all() for v in ck['model_state'].values())
    rows=evaluate(m,model,direction,level,out,compare=not smoke)
    save(out/'completed.json',dict(finished_at=now(),elapsed_seconds=time.perf_counter()-start,
        best_epoch=ck['epoch'],best_validation_score=ck['score'],smoke_only=smoke,evaluation=rows))
    print('[DONE]',tag(direction,level),'smoke' if smoke else 'official',flush=True)


def reuse_baselines():
    """Inference only from the verified existing HIC-iPINN checkpoints."""
    import pandas as pd
    checkpoints={
        'drawdown': (ARCHIVE/'runs/hic/checkpoints/best_route1.pt',
                     'fc4c31aec5006808c9136e5839782f76aab926b3ff3d3d71cfb1d8cf0ea12c0a'),
        'rise': (PROJECT/'提交版程序/上升/checkpoints111111/best_route1.pt',
                 '1b4ea11aff72167ed2338c45286713a83ad711d890359663034a3f454387c6c3'),
    }
    audit_rows=[]
    for direction,(checkpoint,expected_hash) in checkpoints.items():
        assert sha(checkpoint)==expected_hash
        out=ROOT/'runs'/tag(direction,0.)
        assert not (out/'completed.json').exists(), 'Existing imported baseline must not be overwritten.'
        out.mkdir(parents=True,exist_ok=True)
        local=ROOT/'inputs'/(direction+'_baseline.pt')
        if local.exists(): assert sha(local)==expected_hash
        else: shutil.copy2(checkpoint,local)
        m,b,grid=setup(direction,0.)
        ck=torch.load(local,map_location='cpu',weights_only=False)
        model=m.PINN_SpaceTime(width=128,depth=6,t0=0.,t1=m.T_MAX,g_mode='exp',g_tau=1.,zero_init_last=True).to(m.device)
        model.load_state_dict(ck['model_state'],strict=True)
        model.eval()
        rows=evaluate(m,model,direction,0.,out)
        comparisons=[]
        for row in rows:
            rate,day=abs(row['rate_m_d']),row['day']
            if direction=='drawdown':
                original_summary=ROOT.parent/'boundary_only_accuracy_20261112/boundary_only/summary.json'
                prior=next(r for r in read(original_summary)['representative_endpoints'] if r['rate_m_d']==rate and r['day']==day)
                differences={k:abs(row[k]-prior[k]) for k in ('pressure_RMSE_m','phreatic_RMSE_m')}
                assert max(differences.values())<1e-4,differences
                comparisons.append(dict(rate=rate,day=day,existing_result=str(original_summary),metric_differences=differences))
            else:
                result_root=(PROJECT/'3.24上升/上升修改vg/外推预测' if rate==4.5 else PROJECT/'提交版程序/上升/上升结果')
                original_file=result_root/f'库水位上升{rate:g}md预测情况'/'压力水头预测'/f'Day{day}_with_pred.xlsx'
                df=pd.read_excel(original_file)
                with np.load(out/f'v{rate:g}_d{day}.npz') as f:
                    assert np.allclose(df['x_m'].to_numpy(),f['x'].ravel(),atol=1e-7,rtol=0)
                    assert np.allclose(df['y_m'].to_numpy(),f['z'].ravel(),atol=1e-7,rtol=0)
                    error=float(np.max(np.abs(df['PINN_Prediction'].to_numpy()-f['pred'].ravel())))
                assert error<1e-4, (str(original_file),error)
                comparisons.append(dict(rate=rate,day=day,existing_result=str(original_file),sha256=sha(original_file),prediction_max_difference_m=error))
        info=dict(direction=direction,level=0.,origin='existing_verified_HIC_iPINN_checkpoint',optimizer_updates=0,
                  original_checkpoint=str(checkpoint),checkpoint_sha256=expected_hash,
                  source_sha256=sha(ROOT/'sources'/(direction+'.py')),
                  best_epoch=ck['epoch'],best_validation_score=ck['score'],existing_result_checks=comparisons)
        save(out/'run.json',info)
        save(out/'completed.json',dict(**info,finished_at=now(),smoke_only=False,evaluation=rows))
        audit_rows.append(info)
        print('[REUSED BASELINE]',direction,'optimizer updates=0; four existing endpoint results verified',flush=True)
        del model,m,b,ck
        torch.cuda.empty_cache()
    save(ROOT/'baseline_reuse_audit.json',audit_rows)
    protocol=read(ROOT/'protocol.json')
    archive=ROOT/'protocol_fresh_baseline_superseded.json'
    if not archive.exists(): shutil.copy2(ROOT/'protocol.json',archive)
    protocol['baseline_policy']='User requested existing results as 0% controls. Both existing checkpoints were strictly loaded and their four manuscript endpoints verified. No new 0% optimization.'
    protocol['new_training_runs']=4
    protocol['pairing']='Only 2.5% and 5% arms are newly trained, each for the original 30000 epochs, with matched preprocessing RNG, initial network, labels, hyperparameters and validation rules. 0% controls use existing trained HIC-iPINN weights.'
    protocol['limitations']='One training seed and one spatial-noise realization. Existing 0% controls are reused; repeated-training variability has not been independently quantified. This is empirical prediction sensitivity at the manuscript endpoints, not a strict physical error bound or a time-decay curve.'
    save(ROOT/'protocol.json',protocol)


def summarize():
    rows=[]
    for direction in ('drawdown','rise'):
        for level in LEVELS:
            rows.extend(read(ROOT/'runs'/tag(direction,level)/'evaluation.json'))
    assert len(rows)==24
    with (ROOT/'endpoint_comparison.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    save(ROOT/'endpoint_comparison.json',rows)


def batch():
    # This study depends only on HIC-iPINN. Other models neither block the
    # experiment nor contribute results. Existing unrelated jobs are untouched.
    for direction in ('drawdown','rise'):
        baseline=read(ROOT/'runs'/tag(direction,0.)/'completed.json')
        assert baseline['optimizer_updates']==0
        for level in LEVELS[1:]:
            name=tag(direction,level)
            if (ROOT/'runs'/name/'completed.json').exists(): continue
            save(ROOT/'status.json',dict(state='training',model='HIC-iPINN',depends_on_other_models=False,
                updated_at=now(),queue_pid=os.getpid(),current=name))
            with (ROOT/(name+'.log')).open('w',encoding='utf-8') as log:
                result=subprocess.run([sys.executable,'-u','-B',str(Path(__file__)),'worker','--direction',direction,'--level',str(level)],
                                      stdout=log,stderr=subprocess.STDOUT,cwd=ROOT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
            if result.returncode:
                save(ROOT/'status.json',dict(state='failed',updated_at=now(),current=name,returncode=result.returncode))
                raise RuntimeError(f'Worker failed: {name}; inspect its log')
    summarize()
    save(ROOT/'status.json',dict(state='complete',updated_at=now(),arms=6,new_training_runs=4,reused_baselines=2,evaluated_snapshots=24))


def launch():
    assert read(ROOT/'audit.json')['all_checks_passed']
    for direction in ('drawdown','rise'):
        assert (ROOT/'smoke'/tag(direction,.05)/'completed.json').exists()
        assert read(ROOT/'runs'/tag(direction,0.)/'completed.json')['optimizer_updates']==0
    assert not (ROOT/'queue_pid.json').exists(), 'Queue already launched; inspect before restarting.'
    with (ROOT/'queue.log').open('w',encoding='utf-8') as log:
        p=subprocess.Popen([sys.executable,'-u','-B',str(Path(__file__)),'batch'],cwd=ROOT,stdin=subprocess.DEVNULL,
            stdout=log,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0)|getattr(subprocess,'CREATE_NEW_PROCESS_GROUP',0))
    save(ROOT/'queue_pid.json',dict(pid=p.pid,launched_at=now()))
    print('[QUEUE LAUNCHED]',p.pid,flush=True)


if __name__=='__main__':
    torch.set_num_threads(8)
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=['prepare','audit','smoke','worker','reuse_baselines','launch','batch','summarize'])
    parser.add_argument('--direction',choices=['rise','drawdown'])
    parser.add_argument('--level',type=float,choices=LEVELS,default=.05)
    args=parser.parse_args()
    if args.action in ('worker','smoke'):
        if args.direction is None: parser.error('--direction is required')
        worker(args.direction,args.level,args.action=='smoke')
    else:
        globals()[args.action]()
