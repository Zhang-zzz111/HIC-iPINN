"""Snapshot errors for the two validation-selected Ks=0.696, seed 2025 checkpoints."""
import ast
import csv
import json
import os
from pathlib import Path
import sys
from types import MethodType

os.environ["MPLBACKEND"] = "Agg"
sys.dont_write_bytecode = True
import numpy as np
import torch

from extend_reference import KS, OUT
from dataset import contour, quads
from evaluate import load_model
from experiment import DIRECTIONS, PROJECT, case_name, save_json, sha

SCENARIOS = [(8, 37), (27, 11), (47, 6), (45, 7)]
METRICS = ("pressure_MAE_m", "pressure_RMSE_m", "phreatic_MAE_m", "phreatic_RMSE_m")


def install_extrapolation(module, model, direction):
    if direction == "rise":
        path = PROJECT / "提交版程序/上升/修改vgpinn外推.py"
    else:
        path = PROJECT / "提交版程序/下降/下降修改vg外推.py"
        module.H_EXTRAP_DH = 36.0
    tree = ast.parse(path.read_text(encoding="utf-8-sig"))
    reservoir = next(f for f in tree.body if isinstance(f, ast.FunctionDef) and f.name == "Hres_of_t_v")
    network = next(c for c in tree.body if isinstance(c, ast.ClassDef) and c.name == "PINN_SpaceTime")
    forward = next(f for f in network.body if isinstance(f, ast.FunctionDef) and f.name == "forward")
    assert "torch.clamp(ts, -1.0, 3.0)" in ast.unparse(forward)
    forward.name = "forward_day7"
    exec(compile(ast.fix_missing_locations(ast.Module(body=[reservoir, forward], type_ignores=[])), str(path), "exec"),
         module.__dict__)
    model.forward = MethodType(module.forward_day7, model)
    return dict(path=str(path), sha256=sha(path))


def snapshot(direction, m, net, case, day):
    signed_rate = DIRECTIONS[direction]["sign"] * case / 10
    is_extended = case == 45
    refpath = (OUT / "reference" / direction / "day7.npz" if is_extended
               else KS / "references" / direction / (case_name(case) + ".npz"))
    with np.load(refpath) as ref:
        x, z, ids = ref["x"], ref["z"], ref["node_id"]
        psi = ref["psi"] if is_extended else ref["psi"][np.flatnonzero(ref["day"] == day).item()]
        assert len(ids) == len(psi) == 6601 and float(ref["rate_m_d"]) == signed_rate
        if is_extended:
            assert int(ref["day"]) == day
    xp_native, zp_native = contour(quads(direction, ids), x, z, psi)
    xref, zref = m._clean_phreatic_xy(np.round(xp_native, 4), np.round(zp_native, 4), left_x_tol=1e-3)
    z_input = np.round(z, 5)
    truth = psi + (z - z_input)
    def tensor(values):
        return torch.as_tensor(values, dtype=torch.float32, device=m.device).reshape(-1, 1)
    xx, zz = tensor(x), tensor(z_input)
    tt, vv = torch.full_like(xx, float(day)), torch.full_like(xx, signed_rate)
    with torch.inference_mode():
        reservoir = float(m.Hres_of_t_v(tt[:1], vv[:1]).item())
        assert abs(reservoir - (DIRECTIONS[direction]["left"] + day * signed_rate)) < 2e-5
        features = []
        hook = net.net.register_forward_pre_hook(lambda _, args: features.append(args[0].detach().cpu().numpy()))
        pred = net(xx, zz, tt, vv).reshape(-1).cpu().double().numpy()
        hook.remove()
        if is_extended:
            assert np.allclose(np.concatenate(features)[:, 2], 1.1, atol=2e-6)
        nx, nz = DIRECTIONS[direction]["line_grid"]
        xp, zp = m.predict_phreatic_line(net, t_val=float(day), v_val=float(signed_rate), nx=nx, nz=nz,
                                         method="scan", anchor_endpoints=False)
    assert np.isfinite(pred).all() and xp is not None and np.isfinite(zp).all()
    line = m._safe_line_metrics(xp, zp, xref, zref)
    error = pred - truth
    values = [float(np.abs(error).mean()), float(np.sqrt(np.mean(error**2))), float(line["mae"]), float(line["rmse"])]
    assert np.isfinite(values).all() and 600 < line["n"] <= len(xref)
    return dict(scenario=direction, rate_m_d=case / 10, day=day, **dict(zip(METRICS, values))), dict(
        reference=str(refpath), reservoir_level_m=reservoir, pressure_nodes=len(ids), phreatic_points=line["n"],
        predicted_line_grid=[nx, nz], trained_seed=2025)


def main():
    os.chdir(OUT)
    torch.set_num_threads(4)
    rows = []
    details = {}
    for direction in DIRECTIONS:
        m, model, meta = load_model(direction, "retrained")
        assert meta["K_training_m_d"] == meta["K_reference_m_d"] == .696 and m.SEED == 2025
        with (KS / "evaluation" / direction / "retrained/metrics_by_day.csv").open(encoding="utf-8-sig") as f:
            daily = {(abs(float(r["rate_m_d"])), int(r["day"])): r for r in csv.DictReader(f)}
        details[direction] = dict(model=meta, snapshots=[])
        for case, day in SCENARIOS:
            if case == 45:
                details[direction]["extrapolation_source"] = install_extrapolation(m, model, direction)
            row, check = snapshot(direction, m, model, case, day)
            if case != 45:
                prior = daily[(case / 10, day)]
                delta = max(abs(float(prior[k]) - row[k]) for k in METRICS)
                assert delta < 1e-5, (row, prior, delta)
                check["max_difference_from_archived_daily_metrics_m"] = delta
            details[direction]["snapshots"].append(dict(rate=case / 10, day=day, **check))
            rows.append(row)
            print(json.dumps(row), flush=True)
    rows.sort(key=lambda row: (row["scenario"] != "rise", row["rate_m_d"]))
    assert len(rows) == 8
    with (OUT / "Ks0696_retrained_snapshot_metrics.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    save_json(OUT / "metrics_audit.json", details)


if __name__ == "__main__":
    main()
