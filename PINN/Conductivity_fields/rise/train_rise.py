"""Fit and test rise HIC-iPINN models on the three verified Table 6B materials."""
import argparse
import ast
import copy
import csv
import importlib.util
import inspect
import math
import os
import random
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
import numpy as np
import torch
from scipy.interpolate import RegularGridInterpolator

from reference_rise import (ARCHIVE, CASES, STEADY, TEST_RATE, TRAIN_RATES, VALIDATION_RATES,
                            column_lines, mesh, name, nodes, read_json, save_json, sha, spatial_factor)


SEED = 2025
EPOCHS = 30000
BASE_SOURCE_SHA = "724e761c5a122e1b947e12a85c34032fd56754fd35769217d1af8c3553ad0042"
BASE_STEADY_SHA = "5366a83bb13e302c068ceb7097ac482b4a0d72294ff027aacf7cfe24dc189da8"
FIELD_CALLS = {
    "K = K_from_table(psi)": ("K = K_from_table(psi, x, z)", 3),
    "K1 = K_from_table(psi1)": ("K1 = K_from_table(psi1, x1_, z1_)", 1),
    "K = K_from_table(psi.detach())": ("K = K_from_table(psi.detach(), xg, zg)", 1),
}


def seed_all():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)


def model_module(path, case):
    spec = importlib.util.spec_from_file_location("table6b_rise_" + case, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    if m.device.type != "cuda":
        raise RuntimeError("The original experiment uses CUDA")
    assert m.H2 == 157. and m.H_START == 145. and m.V_MIN == 1.0 and m.V_MAX == 4.5
    return m


def function_part(source, func):
    tree = ast.parse(source)
    return next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == func)


def copy_function(source, func):
    node = function_part(source, func)
    return ast.get_source_segment(source, node)


def collect_training_inputs(root, rise_legacy, archive):
    manifest = read_json(rise_legacy.parent / "input_manifest.json")["directions"]["rise"]
    source = rise_legacy / "sources/hic_rise.py"
    steady = Path(manifest["steady_checkpoint"])
    config = Path(manifest["baseline_config"])
    cfg = read_json(config)
    assert sha(source) == cfg["source_sha256"] == BASE_SOURCE_SHA
    assert sha(steady) == cfg["steady_sha256"] == BASE_STEADY_SHA
    assert (cfg["direction"], cfg["switch"], cfg["alpha"], cfg["seed"]) == ("rise", "exp", .12, SEED)
    assert cfg["training_hyperparameters"]["epochs"] == EPOCHS
    inputs = root / "inputs"
    for p, dest in ((source, "rise_original.py"), (steady, "rise_steady_original.pt"),
                    (config, "rise_baseline_config.json")):
        shutil.copyfile(p, inputs / dest)
    split = rise_legacy / "data_cache/rise_splits.json"
    assert sha(split) == manifest["files"]["data_cache/rise_splits.json"]
    shutil.copyfile(split, inputs / "rise_sampling_days.json")
    old_kernel = archive / "sources/H0/hic.py"
    old_samples = archive / "code/review11_train.py"
    text = copy_function(old_kernel.read_text(encoding="utf-8-sig"), "vg_K_mualem")
    (inputs / "vg_kernel.txt").write_text(text, encoding="utf-8")
    text = copy_function(old_samples.read_text(encoding="utf-8-sig"), "display_line")
    (inputs / "q1_display_contour.txt").write_text(text, encoding="utf-8")
    save_json(inputs / "training_provenance.json", {"source": str(source), "source_sha256": sha(source),
              "original_steady": str(steady), "original_steady_sha256": sha(steady),
              "configuration": str(config), "configuration_sha256": sha(config),
              "original_sampling_dates_sha256": sha(split), "conductivity_source": str(old_kernel),
              "conductivity_source_sha256": sha(old_kernel), "contour_source": str(old_samples),
              "contour_source_sha256": sha(old_samples)})


def original_source(root):
    path = root / "inputs/rise_original.py"
    assert sha(path) == BASE_SOURCE_SHA
    return path.read_text(encoding="utf-8-sig")


def steady_path(root, case):
    return root / "initial_models" / case / "steady_initial.pt"


def put_model(root, case, source):
    out = root / "sources" / case / "hic.py"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(source, encoding="utf-8")
    return out


def set_steady_code(source, checkpoint):
    assert checkpoint.is_file()
    source, matches = re.subn(r"^STEADY_CKPT_PATH = .*$", lambda _: "STEADY_CKPT_PATH = " + repr(str(checkpoint)),
                              source, count=1, flags=re.M)
    assert matches == 1
    return source


def configure_model(root, case):
    source = set_steady_code(original_source(root), steady_path(root, case))
    assert source.count("KPA_PER_M = 9.80665") == 1
    source = source.replace("KPA_PER_M = 9.80665", "KPA_PER_M = 9.807")
    field = read_json(root / "inputs/spatial_field.json")
    cv = CASES[case][1]
    parameters = field["levels"][str(cv)]
    physics = (root / "inputs/vg_kernel.txt").read_text(encoding="utf-8")
    physics += f'''

# The spatial coefficient is differentiable with respect to both coordinates.
_KS_WAVES = torch.tensor({field["wave_vectors"]!r}, dtype=torch.float64, device=device)
_KS_PHASES = torch.tensor({field["phases"]!r}, dtype=torch.float64, device=device)


def spatial_Ks_factor(x, z):
    if {cv!r} == 0.0:
        return torch.ones_like(x)
    waves = _KS_WAVES.to(dtype=x.dtype)
    phases = _KS_PHASES.to(dtype=x.dtype)
    g = torch.cos(torch.cat([x, z], dim=1) @ waves.T + phases).sum(dim=1, keepdim=True)
    g = (g * math.sqrt(2.0 / 64.0) - {field["g_mean"]!r}) / {field["g_std"]!r}
    return torch.exp({parameters["sigma"]!r} * g) / {parameters["normalization"]!r}


def K_from_table(psi, x, z):
    return spatial_Ks_factor(x, z) * vg_K_mualem(psi)
'''
    node = function_part(source, "K_from_table")
    lines = source.splitlines(keepends=True)
    source = "".join(lines[:node.lineno - 1]) + physics + "\n" + "".join(lines[node.end_lineno:])
    for old, (new, count) in FIELD_CALLS.items():
        assert source.count(old) == count, old
        source = source.replace(old, new)
    calls = [n for n in ast.walk(ast.parse(source)) if isinstance(n, ast.Call) and
             isinstance(n.func, ast.Name) and n.func.id == "K_from_table"]
    assert len(calls) == 5 and all(len(n.args) == 3 for n in calls)
    return put_model(root, case, source)


def native_reference(root, case, rate):
    path = root / "references" / case / (name(rate) + ".npz")
    audit = read_json(path.with_suffix(".json"))
    assert audit["case"] == case and audit["rise_rate_m_d"] == rate
    assert audit["boundary_and_day0_checks"] == "PASS" and not audit["unconverged"]
    assert audit["array_sha256"] == sha(path)
    return path


def prepare_cache(root, case):
    source = original_source(root)
    schedule = read_json(root / "inputs/rise_sampling_days.json")
    config = read_json(root / "inputs/rise_baseline_config.json")["training_hyperparameters"]
    namespace = {"np": np}
    exec(copy_function(source, "sparsify_field_cache_by_xz"), namespace)
    exec((root / "inputs/q1_display_contour.txt").read_text(encoding="utf-8"), namespace)
    sparse = namespace["sparsify_field_cache_by_xz"]
    display_line = namespace["display_line"]
    grid, elems = mesh(root)
    x, z = grid[:, 1:].T
    train, valid, train_line, valid_line, src = {}, {}, {}, {}, []
    for rate in (*TRAIN_RATES, *VALIDATION_RATES):
        p = native_reference(root, case, rate)
        training = rate in TRAIN_RATES
        target = schedule["training" if training else "validation"][str(rate)]["days"]
        with np.load(p) as ref:
            assert np.array_equal(ref["node_id"], grid[:, 0])
            assert np.array_equal(ref["x"], x) and np.array_equal(ref["z"], z)
            day_lookup = {int(k): i for i, k in enumerate(ref["day"])}
            f = {day: ref["psi"][day_lookup[day]] for day in target}
        case_cache = {day: (x.copy(), z.copy(), psi, max(float(np.percentile(abs(psi), 95)), 1.))
                      for day, psi in f.items()}
        lines = {day: display_line(grid, elems, psi) for day, psi in f.items()}
        if training:
            params = {}
            for k in ("FIELD_X_TARGETS", "FIELD_X_TOL", "FIELD_Z_FRACS"):
                expr = re.search(rf"^    {k} = (\([^\)]*\)|[^\n]*)", source, re.M)[1]
                params[k] = ast.literal_eval(expr)
            train[rate] = sparse(case_cache, x_targets=params["FIELD_X_TARGETS"],
                                 x_tol=params["FIELD_X_TOL"], z_mode="fraction", z_fracs=params["FIELD_Z_FRACS"])
            train_line[rate] = lines
        else:
            valid[rate] = case_cache
            valid_line[rate] = lines
        src.append({"rate": rate, "role": "training" if training else "validation",
                    "path": str(p), "sha256": sha(p), "saved_days": target})
    assert set(train) == set(TRAIN_RATES) and set(valid) == set(VALIDATION_RATES)
    assert all(TEST_RATE not in v for v in (train, valid, train_line, valid_line))
    config.update(preloaded_field_cache=train, preloaded_val_field_cache=valid,
                  preloaded_phreatic_cache=train_line, preloaded_val_phreatic_cache=valid_line)
    path = root / "data_cache" / (case + ".pt")
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"case": case, "kwargs": config, "sources": src}, path)
    save_json(path.with_suffix(".json"), {"sources": src, "cache_sha256": sha(path),
              "number_of_pressure_sensors_by_day": {str(r): {str(d): len(v[0]) for d, v in t.items()}
                                                   for r, t in train.items()},
              "use_of_2p7_transient_targets": False})


def tensor(arr, device):
    return torch.as_tensor(np.ascontiguousarray(arr), dtype=torch.float32, device=device).reshape(-1, 1)


def fit_steady(root, case):
    destination = steady_path(root, case)
    report = destination.with_suffix(".json")
    if report.is_file():
        rec = read_json(report)
        assert rec["status"] == "PASS" and rec["checkpoint_sha256"] == sha(destination)
        return
    initial = root / "inputs/rise_steady_original.pt"
    assert sha(initial) == BASE_STEADY_SHA
    if case == "H2":
        initial = steady_path(root, "H1")
        assert read_json(initial.with_suffix(".json"))["checkpoint_sha256"] == sha(initial)
    launch = put_model(root, case, set_steady_code(original_source(root), initial))
    m = model_module(launch, "steady_" + case)
    data = root / "solver" / case / STEADY / "001/node.csv"
    grid, _ = mesh(root)
    x_np, z_np = grid[:, 1:].T
    psi = nodes(data, grid)[0] - z_np
    x, z, y = [tensor(a, m.device) for a in (x_np, z_np, psi)]
    model = copy.deepcopy(m.STEADY_IC_MODEL).train().requires_grad_(True)
    opt = torch.optim.Adam(model.parameters(), lr=1e-4)
    best, best_state = math.inf, None
    start = time.monotonic()
    for step in range(1, 8001):
        opt.zero_grad(set_to_none=True)
        loss = (model(x, z) - y).square().mean()
        loss.backward()
        opt.step()
        if step % 100 == 0:
            with torch.no_grad():
                error = float((model(x, z) - y).abs().mean())
            if error < best:
                best, best_state = error, copy.deepcopy(model.state_dict())
            if step % 1000 == 0:
                print(f"{case} steady Adam {step}/8000, MAE={best:.6f} m", flush=True)
            if best < .002:
                break
        if step in (2000, 5000):
            for group in opt.param_groups:
                group["lr"] *= .2
    assert best_state is not None
    model.load_state_dict(best_state)

    # Match the optional precision refinement used in the original drawdown experiment.
    if best > .00495:
        model.double()
        xd, zd, yd = x.double(), z.double(), y.double()
        mask = xd[:, 0] < 400.
        factor = (400. - xd[mask]) / 400.
        normalized = (yd[mask] - (float(m.H2) - zd[mask])) / factor / m.PSI_RANGE
        assert float(normalized.abs().max()) < 1
        target_net = torch.atanh(normalized)
        net_xz = torch.cat((2 * xd[mask] / 400. - 1., 2 * (zd[mask] - 120.) / 100. - 1.), dim=1)
        best_state = copy.deepcopy(model.state_dict())
        for stage in range(8):
            use_heads = best < .01
            optimizer = torch.optim.LBFGS(model.parameters(), lr=1., max_iter=2500, history_size=60,
                                         line_search_fn="strong_wolfe", tolerance_grad=1e-10, tolerance_change=1e-12)

            def closure():
                optimizer.zero_grad(set_to_none=True)
                error = model(xd, zd) - yd if use_heads else model.net(net_xz) - target_net
                objective = (1e4 if use_heads else 1e6) * error.square().mean()
                objective.backward()
                return objective

            optimizer.step(closure)
            with torch.no_grad():
                error = float((model(xd, zd) - yd).abs().mean())
            if error < best:
                best, best_state = error, copy.deepcopy(model.state_dict())
            else:
                model.load_state_dict(best_state)
            print(f"{case} steady LBFGS stage {stage + 1}, MAE={best:.6f} m", flush=True)
            if best < .00495:
                break
        model.load_state_dict(best_state)
        model.float()
    xs = np.unique(x_np)
    pts = [np.flatnonzero(x_np == v) for v in xs]
    psi_columns = np.array([psi[inds[np.argsort(z_np[inds])]] for inds in pts])
    interp = RegularGridInterpolator((xs, np.linspace(0, 1, 41)), psi_columns)
    rng = np.random.default_rng(SEED)
    ch_x, eta = rng.uniform(0, 400, 6000), rng.uniform(0, 1, 6000)
    bed = 120 + math.tan(math.radians(2.3)) * ch_x
    ch_z, ch_y = bed + eta * (220 - bed), interp(np.column_stack([ch_x, eta]))
    with torch.no_grad():
        nodal = float((model(x, z) - y).abs().mean())
        interior = float((model(tensor(ch_x, m.device), tensor(ch_z, m.device)) - tensor(ch_y, m.device)).abs().mean())
    status = "PASS" if nodal < .005 and interior < .01 else "FAIL"
    info = {"case": case, "status": status, "native_steady_source": str(data), "initialization": str(initial),
            "native_steady_source_sha256": sha(data), "initialization_sha256": sha(initial),
            "nodal_mae_m": nodal, "interior_mae_m": interior, "adam_steps": step,
            "seconds": time.monotonic() - start}
    if status != "PASS":
        save_json(destination.with_name("failed_fit.json"), info)
        raise RuntimeError(f"{case}: steady field outside archive thresholds {info}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state": model.state_dict(), "case": case}, destination)
    save_json(report, {**info, "checkpoint_sha256": sha(destination)})
    print(f"{case}: verified steady field at nodes {nodal:.6f} m and interior {interior:.6f} m", flush=True)


def physics_audit(root, m, case):
    cv = CASES[case][1]
    field = read_json(root / "inputs/spatial_field.json")
    rng = np.random.default_rng(123)
    xz = np.column_stack((rng.uniform(1, 399, 100), rng.uniform(145, 219, 100)))
    x, z = [torch.tensor(v[:, None], device=m.device, dtype=torch.float64, requires_grad=True) for v in xz.T]
    factor = m.spatial_Ks_factor(x, z)
    expect = spatial_factor(xz, field, cv)
    relative = float(abs(factor.detach().cpu().numpy().ravel() / expect - 1).max())
    grad_error = 0.
    if cv:
        dx, dz = torch.autograd.grad(factor.sum(), (x, z))
        waves, phases = np.array(field["wave_vectors"]), np.array(field["phases"])
        d_g = -(np.sin(xz @ waves.T + phases) @ waves) * math.sqrt(2/64) / field["g_std"]
        analytic = expect[:, None] * field["levels"][str(cv)]["sigma"] * d_g
        numeric = torch.cat((dx, dz), dim=1).detach().cpu().numpy()
        grad_error = float(abs(numeric - analytic).max())
    assert relative < 1e-5 and grad_error < 1e-5

    class TestHeads(torch.nn.Module):
        def forward(self, x, z, t, v):
            return 150 + .05*x - z + .1*t + 0*v

    model = TestHeads()
    t, v = torch.full_like(x, 5., requires_grad=True), torch.full_like(x, TEST_RATE)
    residual = m.pde_residual(model, x, z, t, v).detach()
    h = 1e-3
    q_plus = -.05 * m.K_from_table(model(x+h, z, t, v), x+h, z)
    q_minus = -.05 * m.K_from_table(model(x-h, z, t, v), x-h, z)
    independent = .1 * m.vg_storage_M(model(x, z, t, v)) + (q_plus - q_minus) / (2*h)
    pde_error = float(abs(residual - independent).max().detach())
    assert pde_error < 1e-6, pde_error
    save_json(root / "sources" / case / "physics_audit.json",
              {"status": "PASS", "CV_Ks": cv, "factor_max_relative_error": relative,
               "analytic_spatial_gradient_max_error": grad_error, "PDE_finite_difference_max_error": pde_error})


def evaluate(root, m, model, case, folder):
    p = native_reference(root, case, TEST_RATE)
    with np.load(p) as d:
        data = {k: d[k] for k in ("day", "node_id", "x", "z", "psi", "phreatic_elevation")}
    x, z = tensor(data["x"], m.device), tensor(data["z"], m.device)
    v = torch.full_like(x, TEST_RATE)
    model.eval()
    with torch.no_grad():
        prediction = np.array([model(x, z, torch.full_like(x, float(day)), v).cpu().numpy().ravel()
                               for day in data["day"]])
        steady = m.STEADY_IC_MODEL(x, z).cpu().numpy().ravel()
    assert np.isfinite(prediction).all() and abs(prediction[0] - steady).max() < 1e-6
    grid, _ = mesh(root)
    profile_x, line = column_lines(prediction, grid)
    pressure_mae = abs(prediction - data["psi"]).mean(axis=1)
    line_mae = abs(line - data["phreatic_elevation"]).mean(axis=1)
    out = folder / "test_2p7_predictions.npz"
    np.savez_compressed(out, day=data["day"], node_id=data["node_id"], x=data["x"], z=data["z"], profile_x=profile_x,
                        psi=prediction, reference_psi=data["psi"], phreatic_elevation=line,
                        reference_phreatic_elevation=data["phreatic_elevation"])
    report = {"case": case, "rate_m_d": TEST_RATE, "direction": "rise", "test_excluded_from_training_and_validation": True,
              "reference_sha256": sha(p), "predictions_sha256": sha(out),
              "pressure_head_MAE_day11_m": float(pressure_mae[-1]),
              "phreatic_elevation_MAE_day11_m": float(line_mae[-1]),
              "pressure_head_MAE_days1to11_m": float(pressure_mae[1:].mean()),
              "phreatic_elevation_MAE_days1to11_m": float(line_mae[1:].mean()),
              "daily_pressure_head_MAE_m": pressure_mae.tolist(),
              "daily_phreatic_elevation_MAE_m": line_mae.tolist()}
    save_json(folder / "test_metrics.json", report)
    return report


def worker(root, case, smoke):
    folder = root / ("smoke" if smoke else "runs") / case
    folder.mkdir(parents=True, exist_ok=True)
    done = folder / "completed.json"
    if done.is_file():
        return
    if (folder / "checkpoints/best_route1.pt").exists():
        raise RuntimeError(f"An incomplete run is preserved in {folder}")
    cache = root / "data_cache" / (case + ".pt")
    assert sha(cache) == read_json(cache.with_suffix(".json"))["cache_sha256"]
    data = torch.load(cache, map_location="cpu", weights_only=False)
    for item in data["sources"]:
        assert item["rate"] != TEST_RATE and sha(item["path"]) == item["sha256"]
    source = root / "sources" / case / "hic.py"
    m = model_module(source, case)
    physics_audit(root, m, case)
    config = data["kwargs"]
    config["ckpt_dir"] = str(folder / "checkpoints")
    assert config["epochs"] == EPOCHS and config["best_eval_every"] == 600
    if smoke:
        config.update(epochs=2, n_pde=128, n_bc=64, use_rar=False, best_eval_every=1,
                      t_cap_ramp_epochs=1, data_delay_epochs=0, data_ramp_epochs=1, seep_delay_epochs=0, seep_ramp_epochs=1)
    inspect.signature(m.train_spacetime_causal).bind(**config)
    seed_all()
    m.T_MAX = 30.
    manifest = {"case": case, "direction": "rise", "epochs": config["epochs"], "seed": SEED, "pid": os.getpid(),
                "gpu": torch.cuda.get_device_name(0), "steady_sha256": sha(steady_path(root, case)),
                "training_data_sha256": sha(cache), "source_sha256": sha(source),
                "configuration": {k: v for k, v in config.items() if not k.startswith("preloaded_")}}
    save_json(folder / "run_manifest.json", manifest)
    start = time.monotonic()
    model, _ = m.train_spacetime_causal(**config)
    path = folder / "checkpoints/best_route1.pt"
    best = torch.load(path, map_location=m.device, weights_only=False)
    model.load_state_dict(best["model_state"])
    result = None if smoke else evaluate(root, m, model, case, folder)
    save_json(done, {**manifest, "selected_epoch": int(best["epoch"]), "status": "PASS",
                    "best_checkpoint_sha256": sha(path), "seconds": time.monotonic() - start,
                    "metrics": result})
    print(f"Completed {case} {'smoke test' if smoke else 'full training and independent test'}", flush=True)


def summarize(root):
    geo = root / "results/geostudio_rise27.csv"
    with geo.open(encoding="utf-8", newline="") as f:
        source = {row["case"]: row for row in csv.DictReader(f)}
    rows = []
    for case in CASES:
        status = read_json(root / "runs" / case / "completed.json")
        assert status["epochs"] == EPOCHS and status["status"] == "PASS"
        result = status["metrics"]
        rows.append({"case": case, "CV_Ks": CASES[case][1],
                     "pressure_head_GeoStudio_difference_day11_m": float(source[case]["pressure_head_GeoStudio_difference_day11_m"]),
                     "pressure_head_HIC_iPINN_MAE_days1to11_m": result["pressure_head_MAE_days1to11_m"],
                     "phreatic_elevation_GeoStudio_difference_day11_m": float(source[case]["phreatic_line_GeoStudio_difference_day11_m"]),
                     "phreatic_elevation_HIC_iPINN_MAE_days1to11_m": result["phreatic_elevation_MAE_days1to11_m"],
                     "selected_epoch": status["selected_epoch"]})
    with (root / "results/table6b_rise27.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def launch(root, case, mode):
    folder = root / mode / case
    folder.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, "-B", "-u", str(Path(__file__).absolute()), mode, "--case", case, "--root", str(root)]
    with (folder / "run.log").open("ab") as log:
        return subprocess.Popen(cmd, cwd=root, stdout=log, stderr=subprocess.STDOUT,
                                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))


def await_prepared_steady(root, case):
    steady = steady_path(root, case)
    source = root / "sources" / case / "hic.py"
    deadline = time.monotonic() + 2400
    while time.monotonic() < deadline:
        fit = steady.with_suffix(".json")
        if fit.is_file() and source.is_file():
            recipe = read_json(fit)
            if recipe["status"] == "PASS" and "_KS_PHASES" in source.read_text(encoding="utf-8"):
                assert recipe["checkpoint_sha256"] == sha(steady)
                return
        time.sleep(4)
    raise TimeoutError(f"Verified steady model still pending for {case}")


def batch(root, wait_for_initials):
    status = root / "training_status.json"
    children = {}
    for case in CASES:
        save_json(status, {"state": "preflight", "case": case, "running": {k: p.pid for k, p in children.items()}})
        if not (root / "data_cache" / (case + ".pt")).is_file():
            prepare_cache(root, case)
        if wait_for_initials:
            await_prepared_steady(root, case)
        else:
            fit_steady(root, case)
            configure_model(root, case)
        if not (root / "smoke" / case / "completed.json").is_file():
            result = launch(root, case, "smoke").wait()
            if result:
                raise RuntimeError(f"{case} smoke test failed, exit {result}")
        if not (root / "runs" / case / "completed.json").is_file():
            children[case] = launch(root, case, "runs")
    save_json(status, {"state": "training", "pids": {case: p.pid for case, p in children.items()},
                      "epochs_per_case": EPOCHS})
    codes = {case: process.wait() for case, process in children.items()}
    if any(codes.values()):
        save_json(status, {"state": "failed", "worker_returncodes": codes})
        raise RuntimeError(f"Training worker failures: {codes}")
    summarize(root)
    save_json(status, {"state": "complete", "worker_returncodes": codes, "epochs_per_case": EPOCHS})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("batch", "initials", "smoke", "runs", "summary"))
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--legacy-rise", type=Path)
    p.add_argument("--archive", type=Path, default=ARCHIVE)
    p.add_argument("--case", choices=list(CASES))
    p.add_argument("--wait-for-initials", action="store_true")
    args = p.parse_args()
    if args.legacy_rise:
        collect_training_inputs(args.root, args.legacy_rise, args.archive)
    if args.mode == "batch":
        batch(args.root, args.wait_for_initials)
    elif args.mode == "initials":
        for case in CASES:
            fit_steady(args.root, case)
            configure_model(args.root, case)
    elif args.mode == "summary":
        summarize(args.root)
    else:
        worker(args.root, args.case, args.mode == "smoke")


if __name__ == "__main__":
    main()
