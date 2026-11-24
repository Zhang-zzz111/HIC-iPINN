"""Reproducible switch sensitivity study using the frozen, official HIC-iPINNs.

Commands: prepare, smoke, batch, worker, summarize. Local trusted caches only.
The original main-program preprocessing and training keyword arguments are
extracted with AST; no training equations/schedules are reimplemented here.
"""
from __future__ import annotations

import argparse
import ast
import contextlib
import csv
import hashlib
import importlib.util
import inspect
import json
import math
import os
from pathlib import Path
import random
import re
import statistics
import subprocess
import sys
import time
import traceback
from datetime import datetime

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("PYTHONIOENCODING", "utf-8")
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="backslashreplace")
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
SEEDS = (2025, 2026, 2027)
DIRECTIONS = ("drawdown",)  # Rising results are frozen/reused, never retrained here.
VARIANTS = (("exp", .12), ("exp", .06), ("exp", .24),
            ("tanh", .12), ("rational", .12))
TEST_SPEEDS = (.8, 2.7, 4.5, 4.7)
PROGRESS = (.01, .03, .1, .25, .5, .75, 1.)
SOURCE_DIR = ROOT / "sources"
RUNS = ROOT / "runs"
DATA = ROOT / "data_cache"


def now():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(tmp, path)


def save_csv(path, rows):
    if not rows:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_source(direction):
    if direction not in DIRECTIONS:
        raise ValueError('This supplementary study trains drawdown only; rise is reused.')
    path = SOURCE_DIR / f"hic_{direction}.py"
    tree = ast.parse(path.read_text(encoding="utf-8-sig"))
    # Refuse the originals' random-initial-field fallback if the weight is missing.
    steady_path = next(ast.literal_eval(n.value) for n in tree.body
                       if isinstance(n, ast.Assign) and any(
                           isinstance(t, ast.Name) and t.id == "STEADY_CKPT_PATH" for t in n.targets))
    if not Path(steady_path).is_file():
        raise FileNotFoundError(steady_path)
    spec = importlib.util.spec_from_file_location(f"hic_{direction}_sensitivity", path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = m
    spec.loader.exec_module(m)
    if m.device.type != "cuda":
        raise RuntimeError("This batch requires the verified CUDA environment.")
    return m, tree


def main_parts(tree, direction):
    main = next(n for n in tree.body if isinstance(n, ast.If)
                and "__name__" in ast.unparse(n.test))
    stop_name = "ckpt_dir" if direction == "rise" else "OUTPUT_ROOT_DIR"
    prefix = []
    for n in main.body:
        if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == stop_name
                                            for t in n.targets):
            break
        prefix.append(n)
    calls = [n for n in ast.walk(main) if isinstance(n, ast.Call)
             and isinstance(n.func, ast.Name) and n.func.id == "train_spacetime_causal"]
    assert len(calls) == 1
    return prefix, calls[0]


def cache_summary(cache):
    return {str(v): {"days": sorted(vc), "points": {str(d): len(vc[d][0]) for d in sorted(vc)}}
            for v, vc in sorted(cache.items())}


def prepare(direction):
    DATA.mkdir(exist_ok=True)
    m, tree = load_source(direction)
    prefix, call = main_parts(tree, direction)
    ns = m.__dict__
    seed_all(2025)  # freeze all data selection once, shared by every run
    exec(compile(ast.Module(body=prefix, type_ignores=[]), str(SOURCE_DIR / f"hic_{direction}.py"), "exec"), ns)
    ns["ckpt_dir"] = "__PER_RUN_CHECKPOINTS__"
    kwargs = {kw.arg: eval(compile(ast.Expression(kw.value), "<official train kwargs>", "eval"), ns)
              for kw in call.keywords}
    sign = 1 if direction == "rise" else -1
    train = kwargs["preloaded_field_cache"]
    val = kwargs["preloaded_val_field_cache"]
    assert set(train) == {sign * v for v in (1., 2., 3.)}
    assert set(val) == {sign * v for v in (1.5, 2.5)}
    ph = kwargs["preloaded_phreatic_cache"]
    assert ph and set(ph) == set(train) and kwargs["use_data_constraint"]
    assert all(vc for c in (train, val, ph) for vc in c.values())

    cn = "上升" if direction == "rise" else "下降"
    test_root = Path(r"G:\Software\Pycharm\Project1\提交版程序") / cn / (cn + "数据") / "瞬态渗流场" / "预测数据"
    test = {}
    ph_test = {}
    for speed in TEST_SPEEDS:
        case = test_root / "压力水头数据" / f"库水位{cn}{speed:g}md"
        vc = m.build_field_cache_from_excels(str(case), value_is_total_head=False,
                                             value_is_kpa=False, validate_total_head=True)
        # No t=0 in transient accuracy averages: the initial field is shared.
        test[sign * speed] = {d: a for d, a in vc.items() if 0 < d <= math.floor(30. / speed + 1e-10)}
        matches = [p for p in (test_root / "浸润线数据").iterdir()
                   if p.is_file() and re.search(rf"{cn}\s*{re.escape(f'{speed:g}')}(?:md)?$", p.stem)]
        assert len(matches) == 1, matches
        pc = m.build_phreatic_cache_from_table(str(matches[0]))
        ph_test[sign * speed] = {d: a for d, a in pc.items() if d in test[sign * speed]}
        assert test[sign * speed] and ph_test[sign * speed]
    assert not (set(test) & (set(train) | set(val)))

    roots = [Path(ns["TRAIN_CASES_ROOT"]), Path(ns["PHREATIC_ROOT_DIR"]), test_root]
    files = sorted({p for root in roots for p in root.rglob("*")
                    if p.is_file() and p.suffix.lower() in (".xlsx", ".csv", ".xls")})
    manifest = [{"path": str(p), "bytes": p.stat().st_size, "sha256": sha(p)} for p in files]
    save_json(DATA / f"{direction}_input_files.json", manifest)
    bundle = {"kwargs": kwargs, "tmax": float(ns["T_MAX"]), "test": test, "test_phreatic": ph_test,
              "source_sha256": sha(SOURCE_DIR / f"hic_{direction}.py"),
              "steady_sha256": sha(m.STEADY_CKPT_PATH), "prepared_at": now()}
    torch.save(bundle, DATA / f"{direction}.pt")
    save_json(DATA / f"{direction}_splits.json", {
        "training": cache_summary(train), "validation": cache_summary(val),
        "test": cache_summary(test), "training_phreatic": cache_summary(ph),
        "epochs": kwargs["epochs"], "pde_points_per_epoch": kwargs["n_pde"],
        "source_sha256": bundle["source_sha256"], "steady_sha256": bundle["steady_sha256"],
        "test_excludes_day0": True, "tmax": bundle["tmax"]})
    print(f"[PREPARED] {direction}: train={sorted(train)}, val={sorted(val)}, test={sorted(test)}", flush=True)


def install_switch(m, kind, alpha):
    original_g = m.PINN_SpaceTime.g

    def switch(self, t, v=None):
        if v is None:
            raise ValueError("Per-scenario rate v is required for sensitivity gates.")
        s = torch.clamp(t / (m.Tend_of_v(v) + 1e-12), 0., 1.)
        c = alpha * math.log(2.)
        if kind == "exp":
            return 1. - torch.exp(-s / alpha)
        if kind == "tanh":
            return torch.tanh(math.atanh(.5) * s / c)
        if kind == "rational":
            if not 0 < c < .5:
                raise ValueError("Rational gate requires 0 < alpha*ln(2) < 0.5.")
            b = c / (1. - 2. * c)
            return s * (1. + b) / (s + b)
        raise ValueError(kind)

    m.PINN_SpaceTime.g = switch
    return original_g


def tensor(m, values, grad=False):
    return torch.tensor(np.asarray(values), dtype=torch.float32, device=m.device).reshape(-1, 1).requires_grad_(grad)


def quadrature_points(m, nx, nz):
    def composite(n):
        assert n % 4 == 0
        q, w = np.polynomial.legendre.leggauss(4)
        k = n // 4
        return ((np.arange(k)[:, None] + (q + 1.) / 2.) / k).ravel(), np.tile(w / (2. * k), k)
    u, wu = composite(nx)
    v, wv = composite(nz)
    xx, vv = np.meshgrid(u * m.DOMAIN_L, v, indexing="ij")
    bed = m.Z0_BED + m.tan_theta * xx
    height = m.Z_TOP - bed
    weights = m.DOMAIN_L * height * wu[:, None] * wv[None, :]
    interior = (xx.ravel(), (bed + height * vv).ravel(), weights.ravel())
    b, wb = composite(nx * 2)
    L, z0, zt, slope = m.DOMAIN_L, m.Z0_BED, m.Z_TOP, m.tan_theta
    boundaries = [
        ("left", np.zeros_like(b), z0 + (zt-z0)*b, wb*(zt-z0), -1., 0.),
        ("right", np.full_like(b, L), z0+slope*L+(zt-z0-slope*L)*b, wb*(zt-z0-slope*L), 1., 0.),
        ("top", L*b, np.full_like(b, zt), wb*L, 0., 1.),
        # n*ds/dx = (slope, -1): no missing inclined-boundary length factor.
        ("bed", L*b, z0+slope*L*b, wb*L, slope, -1.)]
    return interior, boundaries


def physical_values(m, model, x, z, tval, vval, storage=False, residual=False):
    outputs = []
    for first in range(0, len(x), 2048):
        xt = tensor(m, x[first:first+2048], True)
        zt = tensor(m, z[first:first+2048], True)
        tt = torch.full_like(xt, tval).requires_grad_(True)
        vt = torch.full_like(xt, vval)
        with torch.enable_grad():
            if residual:
                result = m.pde_residual(model, xt, zt, tt, vt)
            else:
                psi = model(xt, zt, tt, vt)
                px, pz, pt = torch.autograd.grad(psi.sum(), (xt, zt, tt))
                if storage:
                    result = m.vg_storage_M(psi) * pt
                else:
                    K = m.K_from_table(psi)
                    result = torch.cat((-K*px, -K*(pz+1.)), dim=1)
        outputs.append(result.detach().cpu().double().numpy())
    values = np.concatenate(outputs)
    if not np.isfinite(values).all():
        raise FloatingPointError("Nonfinite physical evaluation.")
    return values


def mass_balance(m, model, t, v, grid):
    (x, z, w), boundaries = grid
    sd = float(np.dot(w, physical_values(m, model, x, z, t, v, storage=True).ravel()))
    flux = {}
    for name, xb, zb, wb, nx, nz in boundaries:
        q = physical_values(m, model, xb, zb, t, v)
        flux[name] = float(np.dot(wb, nx*q[:, 0] + nz*q[:, 1]))
    imbalance = sd + sum(flux.values())
    denominator = abs(sd) + sum(abs(q) for q in flux.values())
    return {"storage_rate_m2_d": sd, **{f"Q_{k}_m2_d": val for k, val in flux.items()},
            "imbalance_m2_d": imbalance, "denominator_m2_d": denominator,
            "MB_percent": 100.*abs(imbalance)/(denominator+1e-12)}


def test_metrics(m, model, bundle, out, smoke=False):
    model.eval()
    pressure_rows, ph_rows, physics_rows = [], [], []
    items = sorted(bundle["test"].items())
    if smoke:
        items = items[:1]
    case_rmses, case_maes, case_r2s = [], [], []
    for v, vc in items:
        errors, truths = [], []
        days = sorted(vc)[:1] if smoke else sorted(vc)
        for day in days:
            x, z, true, _ = vc[day]
            predictions = []
            with torch.no_grad():
                for start in range(0, len(x), 16384):
                    xt = tensor(m, x[start:start+16384])
                    zt = tensor(m, z[start:start+16384])
                    predictions.append(model(xt, zt, torch.full_like(xt, float(day)),
                                             torch.full_like(xt, float(v))).cpu().numpy().ravel())
            pred = np.concatenate(predictions).astype(float)
            err = pred - true
            assert np.isfinite(err).all()
            errors.append(err)
            truths.append(np.asarray(true))
            pressure_rows.append({"v": v, "day": day, "nodes": len(err),
                                  "RMSE_m": float(np.sqrt(np.mean(err**2))),
                                  "MAE_m": float(np.mean(abs(err))), "max_abs_m": float(np.max(abs(err)))})
            if day in bundle["test_phreatic"][v]:
                phm = m.eval_phreatic_against_cache(model, day_index=day, t_eval=float(day),
                         device_unused=None, ph_cache=bundle["test_phreatic"][v], v_val=v,
                         n_x=201, n_z=401, method="scan", front_x_max=80.)
                if phm is not None:
                    ph_rows.append({"v": v, "day": day, **{k: float(val) for k, val in phm.items()
                                    if isinstance(val, (float, int, np.number))}})
        e, y = np.concatenate(errors), np.concatenate(truths)
        case_rmses.append(float(np.sqrt(np.mean(e**2))))
        case_maes.append(float(np.mean(abs(e))))
        case_r2s.append(float(1.-np.sum(e**2)/np.sum((y-y.mean())**2)))
    save_csv(out / "pressure_by_case_day.csv", pressure_rows)
    save_csv(out / "phreatic_by_case_day.csv", ph_rows)

    # Uniform-area, fixed independent Sobol spatial points; same for all variants/seeds.
    uv = torch.quasirandom.SobolEngine(2, scramble=True, seed=719).draw(512 if smoke else 4096).double().numpy()
    h0, L, slope = m.Z_TOP-m.Z0_BED, m.DOMAIN_L, m.tan_theta
    area = L*(h0-.5*slope*L)
    x = 2.*area*uv[:, 0]/(h0+np.sqrt(h0*h0-2.*slope*area*uv[:, 0]))
    z = m.Z0_BED+slope*x+(h0-slope*x)*uv[:, 1]
    coarse = quadrature_points(m, 16 if smoke else 128, 8 if smoke else 64)
    fine = quadrature_points(m, 32 if smoke else 256, 16 if smoke else 128)
    all_residuals = []
    for v, _ in items:
        for s in ((.1,) if smoke else PROGRESS):
            t = s*30./abs(v)
            r = abs(physical_values(m, model, x, z, t, v, residual=True).ravel())
            all_residuals.append(r)
            a = mass_balance(m, model, t, v, coarse)
            b = mass_balance(m, model, t, v, fine)
            physics_rows.append({"v": v, "s": s, "t_days": t, "PDE_mean_abs_per_day": float(r.mean()),
                "PDE_p95_per_day": float(np.quantile(r, .95)), **b,
                "MB_coarse_percent": a["MB_percent"],
                "MB_refinement_diff_percentage_points": abs(a["MB_percent"]-b["MB_percent"])})
            print(f"[PHYSICS] v={v:g} s={s:g} mean|R|={r.mean():.4e} MB={b['MB_percent']:.4g}%", flush=True)
    save_csv(out / "physics_by_case_progress.csv", physics_rows)
    r = np.concatenate(all_residuals)
    return {"pressure_RMSE_m": statistics.mean(case_rmses), "pressure_MAE_m": statistics.mean(case_maes),
            "pressure_R2": statistics.mean(case_r2s),
            "PDE_mean_abs_per_day": float(r.mean()), "PDE_p95_per_day": float(np.quantile(r, .95)),
            "MB_mean_percent": statistics.mean(row["MB_percent"] for row in physics_rows),
            "MB_max_percent": max(row["MB_percent"] for row in physics_rows),
            "MB_quadrature_max_diff_pp": max(row["MB_refinement_diff_percentage_points"] for row in physics_rows),
            "test_snapshots": len(pressure_rows), "test_node_values": sum(row["nodes"] for row in pressure_rows),
            "accuracy_aggregation": "equal weight per speed; all available transient integer days within each speed",
            "physics_aggregation": "equal weight per speed and normalized progress",
            "phreatic_RMSE_m": (statistics.mean(row["rmse"] for row in ph_rows) if ph_rows else None)}


def gate_checks(m, original_g, kind, alpha):
    model = m.PINN_SpaceTime().to(m.device)
    sign = 1 if m.H_START < 160. else -1
    vv = tensor(m, [sign*.8, sign*2.7, sign*4.7])
    tt = math.log(2.)*alpha*m.Tend_of_v(vv)
    assert torch.allclose(model.g(tt, vv), torch.full_like(tt, .5), atol=2e-6)
    assert torch.equal(model.g(torch.zeros_like(tt), vv), torch.zeros_like(tt))
    s = torch.linspace(0., 1., 1001, device=m.device).view(-1, 1)
    vs = torch.full_like(s, sign*2.7)
    g = model.g(s*m.Tend_of_v(vs), vs)
    assert torch.all(g[1:] >= g[:-1]) and g.min() >= 0 and g.max() <= 1
    if kind == "exp" and alpha == .12:
        assert torch.allclose(g, original_g(model, s*m.Tend_of_v(vs), vs), atol=1e-7, rtol=1e-6)
    # Test preservation of the initial field with a nonzero correction network.
    with torch.no_grad():
        model.net[-1].bias.fill_(.3)
        x = tensor(m, [1., 50., 200., 399.])
        z = m.z_bed(x) + .5*(m.Z_TOP-m.z_bed(x))
        psi = model(x, z, torch.zeros_like(x), torch.full_like(x, sign*2.7))
        base = m.STEADY_IC_MODEL(x, z).clamp(-m.CLAMP_BC, m.CLAMP_BC)
        assert torch.equal(psi, base)
    print(f"[GATE VERIFIED] {kind} alpha={alpha:g}", flush=True)


def run_id(direction, kind, alpha, seed):
    return f"{direction}_{kind}_alpha{alpha:.2f}_seed{seed}"


class ProgressStream:
    def __init__(self, wrapped, folder, config):
        self.wrapped, self.folder, self.config = wrapped, folder, config
        self.pending = ""
        self.start = time.perf_counter()

    def write(self, text):
        self.wrapped.write(text)
        self.wrapped.flush()
        self.pending += text
        while "\n" in self.pending:
            line, self.pending = self.pending.split("\n", 1)
            mt = re.search(r"Ep\s*(\d+)\s*/\s*(\d+).*Loss=([\d.eE+\-]+|nan|inf)", line)
            if mt:
                ep, total = map(int, mt.group(1, 2))
                if not math.isfinite(float(mt.group(3))):
                    raise FloatingPointError(f"Nonfinite training loss at epoch {ep}")
                save_json(self.folder / "progress.json", {**self.config, "status": "training",
                          "epoch": ep, "total_epochs": total, "elapsed_train_seconds": time.perf_counter()-self.start,
                          "updated_at": now(), "last_log": line})
        return len(text)

    def flush(self):
        self.wrapped.flush()


def worker(direction, kind, alpha, seed, smoke=False):
    out = (ROOT / "smoke" if smoke else RUNS) / run_id(direction, kind, alpha, seed)
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'checkpoints').exists() or (out / 'model_with_config.pt').exists():
        raise RuntimeError(f'Refuse to overwrite existing trial weights: {out}')
    m, _ = load_source(direction)
    bundle = torch.load(DATA / f"{direction}.pt", map_location="cpu", weights_only=False)
    assert bundle["source_sha256"] == sha(SOURCE_DIR / f"hic_{direction}.py")
    assert bundle["steady_sha256"] == sha(m.STEADY_CKPT_PATH)
    m.T_MAX = bundle["tmax"]
    original_g = install_switch(m, kind, alpha)
    gate_checks(m, original_g, kind, alpha)
    kwargs = bundle["kwargs"]
    kwargs["ckpt_dir"] = str(out / "checkpoints")
    config = {"direction": direction, "switch": kind, "alpha": alpha, "seed": seed,
              "smoke_test_only": smoke, "started_at": now(), "source_sha256": bundle["source_sha256"],
              "steady_sha256": bundle["steady_sha256"], "gpu": torch.cuda.get_device_name(),
              "pytorch": torch.__version__, "python": sys.version,
              "s50": alpha*math.log(2.), "data_bundle_sha256": sha(DATA / f"{direction}.pt")}
    # Include actual default hyperparameters as well as official-main overrides.
    effective = {k: p.default for k, p in inspect.signature(m.train_spacetime_causal).parameters.items()
                 if p.default is not inspect.Parameter.empty}
    effective.update(kwargs)
    config["training_hyperparameters"] = {k: val for k, val in effective.items() if not k.startswith("preloaded_")}
    save_json(out / "config.json", config)
    if smoke:
        kwargs.update(epochs=3, best_eval_every=0)
    seed_all(seed)  # paired initialization and RNG start across the five variants
    torch.backends.cudnn.benchmark = False
    started = time.perf_counter()
    with contextlib.redirect_stdout(ProgressStream(sys.stdout, out, config)):
        model, _ = m.train_spacetime_causal(**kwargs)
    torch.cuda.synchronize()
    train_seconds = time.perf_counter()-started
    state = {k: val.detach().cpu() for k, val in model.state_dict().items()}
    torch.save({"model_state": state, "config": config, "T_MAX": m.T_MAX}, out / "model_with_config.pt")
    # Verify saved/reloaded model prediction equivalence before evaluation.
    reloaded = m.PINN_SpaceTime(t1=m.T_MAX).to(m.device)
    reloaded.load_state_dict(torch.load(out / "model_with_config.pt", weights_only=False)["model_state"])
    with torch.no_grad():
        x = tensor(m, [5., 100., 250.])
        z = m.z_bed(x)+20.
        t = torch.ones_like(x)
        v = torch.full_like(x, 2.7 if direction == "rise" else -2.7)
        assert torch.equal(model(x, z, t, v), reloaded(x, z, t, v))
    del reloaded
    save_json(out / "progress.json", {"status": "evaluating", "updated_at": now(), "train_seconds": train_seconds})
    metrics = test_metrics(m, model, bundle, out, smoke=smoke)
    best = Path(kwargs["ckpt_dir"]) / "best_route1.pt"
    best_meta = torch.load(best, map_location="cpu", weights_only=False) if best.exists() else {}
    if not smoke and not best.exists():
        raise RuntimeError("No validation-selected checkpoint was saved.")
    result = {"run_id": out.name, "direction": direction, "switch": kind, "alpha": alpha, "seed": seed,
              "status": "smoke_passed" if smoke else "complete", "finished_at": now(),
              "train_seconds": train_seconds, "best_epoch": best_meta.get("epoch"),
              "best_validation_score": best_meta.get("score"), **metrics}
    save_json(out / "result.json", result)
    save_json(out / "progress.json", result)
    print(f"[COMPLETE] {out.name} train_seconds={train_seconds:.2f}", flush=True)


def summarize():
    rows = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(RUNS.glob("*/result.json"))]
    save_csv(ROOT / "individual_results.csv", rows)
    metrics = ("pressure_RMSE_m", "pressure_MAE_m", "pressure_R2", "PDE_mean_abs_per_day",
               "PDE_p95_per_day", "MB_mean_percent", "MB_max_percent", "phreatic_RMSE_m", "train_seconds")
    groups = []
    for direction in DIRECTIONS:
        for kind, alpha in VARIANTS:
            group = [r for r in rows if r["direction"] == direction and r["switch"] == kind and r["alpha"] == alpha]
            if not group:
                continue
            row = {"direction": direction, "switch": kind, "alpha": alpha, "n_completed": len(group),
                   "target_repetitions": 3, "all_repetitions_complete": len(group) == 3}
            for key in metrics:
                vals = [r[key] for r in group if r.get(key) is not None and math.isfinite(r[key])]
                row[key+"_mean"] = statistics.mean(vals) if vals else None
                row[key+"_sample_std"] = statistics.stdev(vals) if len(vals) > 1 else None
            groups.append(row)
    save_csv(ROOT / "summary_mean_sample_std.csv", groups)
    return rows


def batch():
    ROOT.mkdir(exist_ok=True)
    lock = ROOT / "batch.lock"
    # Exclusive creation prevents accidentally starting two GPU queues.
    with lock.open("x", encoding="utf-8") as f:
        f.write(str(os.getpid()))
    started = now()
    jobs = [(direction, kind, alpha, seed) for seed in SEEDS for kind, alpha in VARIANTS
            for direction in DIRECTIONS]
    try:
        for index, (direction, kind, alpha, seed) in enumerate(jobs):
            rid = run_id(direction, kind, alpha, seed)
            folder = RUNS / rid
            folder.mkdir(parents=True, exist_ok=True)
            if (folder / "result.json").exists():
                continue
            if (ROOT / "STOP_AFTER_CURRENT_RUN").exists():
                save_json(ROOT / "batch_status.json", {"status": "stopped_between_runs", "updated_at": now()})
                return
            status = {"status": "running", "started_at": started, "updated_at": now(), "pid": os.getpid(),
                      "current_run": rid, "position": index+1, "total_runs": len(jobs),
                      "completed": len(list(RUNS.glob("*/result.json")))}
            command = [sys.executable, "-u", str(Path(__file__).resolve()), "worker", "--direction", direction,
                       "--kind", kind, "--alpha", str(alpha), "--seed", str(seed)]
            with (folder / "run.log").open("a", encoding="utf-8") as log:
                child = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                         env={**os.environ, "PYTHONIOENCODING": "utf-8"})
                status["worker_pid"] = child.pid
                save_json(ROOT / "batch_status.json", status)
                rc = child.wait()
            summarize()
            if rc != 0:
                save_json(ROOT / "batch_status.json", {**status, "status": "failed", "exit_code": rc, "updated_at": now()})
                raise RuntimeError(f"Run failed: {rid}; see {folder / 'run.log'}")
        save_json(ROOT / "batch_status.json", {"status": "complete", "completed": len(summarize()),
                                               "total_runs": len(jobs), "finished_at": now(), "started_at": started})
    finally:
        lock.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("prepare", "smoke", "worker", "batch", "summarize"))
    parser.add_argument("--direction", choices=DIRECTIONS, default="drawdown")
    parser.add_argument("--kind", choices=("exp", "tanh", "rational"), default="exp")
    parser.add_argument("--alpha", type=float, default=.12)
    parser.add_argument("--seed", type=int, default=2025)
    args = parser.parse_args()
    torch.set_num_threads(8)
    if args.command == "prepare":
        prepare(args.direction)
    elif args.command in ("smoke", "worker"):
        worker(args.direction, args.kind, args.alpha, args.seed, smoke=args.command == "smoke")
    elif args.command == "batch":
        batch()
    else:
        summarize()
