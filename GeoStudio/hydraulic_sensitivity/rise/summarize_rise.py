"""Verify native rise solves and reproduce the reviewer 11 spatial and temporal averages."""
import argparse
import csv
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pandas as pd

from run_rise import CASES, DAYS, RISE, STEADY, SOURCE_HASH, conductivity, digest, save_json


def mesh(source):
    tree = ET.parse(source)
    elements = tree.findall("MeshItems/Elements/EL")
    used = {int(i) for element in elements for i in element.get("Node").split(",")}
    nodes = sorted((int(row.get("ID")), float(row.get("X")), float(row.get("Y")))
                   for row in tree.findall("MeshItems/Nodes/N") if int(row.get("ID")) in used)
    grid = np.array(nodes)
    assert len(elements) == 6400 and len(nodes) == len(used) == 6601
    return grid


def total_heads(path, node_id):
    rows = pd.read_csv(path, usecols=["Node", "TotalHead"]).set_index("Node")
    assert rows.index.is_unique and set(rows.index) == set(node_id)
    data = rows.loc[node_id, "TotalHead"].to_numpy()
    assert np.isfinite(data).all()
    return data


def vertical_columns(x, z):
    xs = np.unique(x)
    columns = []
    for xv in xs:
        ids = np.where(x == xv)[0]
        columns.append(ids[np.argsort(z[ids])])
    assert len(columns) == 161 and all(len(col) == 41 for col in columns)
    return xs, np.asarray(columns)


def phreatic_lines(pressure, z, columns):
    # Highest downward sign crossing when moving up a column, as in column_line().
    ordered_p = pressure[:, columns]
    crossing = (ordered_p[:, :, :-1] >= 0) & (ordered_p[:, :, 1:] < 0)
    if not crossing.any(axis=2).all():
        raise ValueError("Missing phreatic crossing in at least one vertical column")
    k = crossing.shape[2] - 1 - crossing[:, :, ::-1].argmax(axis=2)
    j = np.arange(len(columns))[None, :]
    low, high = columns[j, k], columns[j, k + 1]
    d = np.arange(len(pressure))[:, None]
    p0, p1 = pressure[d, low], pressure[d, high]
    return z[low] - p0 * (z[high] - z[low]) / (p1 - p0)


def convergence(folder):
    table = pd.read_csv(folder / "iteration.csv")
    value = int(table["PressureHeadUnconvNodes"].iloc[-1])
    return {"last_iteration": int(table["Iteration"].iloc[-1]), "unconverged_nodes": value}


def native_material(folder, case):
    table = pd.read_csv(folder / "gauss.csv")
    ks, a, n = CASES[case]
    suction = np.maximum(-table["PoreWaterPressure"].to_numpy(), 0)
    expected = conductivity(suction, ks, a, n)
    expected[suction == 0] = ks
    mask = expected > 1e-10
    rel = np.abs(table["XFinalConductivity"].to_numpy()[mask] / expected[mask] - 1)
    theta = .08 + .37 * (1 + (suction / a) ** n) ** (-(1 - 1 / n))
    theta_mae = float(np.abs(table["VolWaterContent"].to_numpy() - theta).mean())
    assert len(table) == 25600 and rel.max() < .005 and theta_mae < 1e-6, (
        case, len(table), float(rel.max()), theta_mae)
    return {"integration_points": len(table), "conductivity_points_checked": int(mask.sum()),
            "max_relative_K_difference": float(rel.max()), "mean_relative_K_difference": float(rel.mean()),
            "mean_absolute_volumetric_water_content_difference": theta_mae}


def extract(root, case, grid, columns, xs):
    folder = root / "solver" / case
    model_hash = digest(folder / "reference.xml")
    runs = [json.loads((folder / (name + "_run.json")).read_text(encoding="utf-8"))
            for name in (STEADY, RISE)]
    assert all(run["returncode"] == 0 and run["project_sha256"] == model_hash for run in runs)
    ids, z = grid[:, 0].astype(int), grid[:, 2]
    steady_dir = folder / STEADY / "001"
    steady = total_heads(steady_dir / "node.csv", ids)
    iterations = {"steady": convergence(steady_dir)}
    pressure = []
    max_boundary_diff = 0.
    for d in range(DAYS + 1):
        sub = folder / RISE / f"{d:03d}"
        heads = total_heads(sub / "node.csv", ids)
        if d:
            iterations[f"day_{d:02d}"] = convergence(sub)
        else:
            initial_diff = float(np.abs(heads - steady).max())
            assert initial_diff < 1e-6, (case, initial_diff)
        expected = np.array([145 + 2.7 * d, 157.])
        actual = heads[[columns[0, 0], columns[-1, 0]]]
        max_boundary_diff = max(max_boundary_diff, float(np.abs(actual - expected).max()))
        pressure.append(heads - z)
    assert max_boundary_diff < 1e-6, (case, max_boundary_diff)
    field = np.array(pressure)
    lines = phreatic_lines(field, z, columns)
    out = root / "results" / "fields" / (case + ".npz")
    np.savez_compressed(out, node_id=ids, x=grid[:, 1], z=z, day=np.arange(DAYS + 1),
                        rate_m_d=2.7, psi=field, profile_x=xs, phreatic_elevation=lines)
    check = {"project_sha256": model_hash, "fields_sha256": digest(out),
             "saved_transient_days": list(range(1, DAYS + 1)),
             "steady_to_day0_max_abs_difference_m": initial_diff,
             "bottom_boundary_max_abs_difference_m": max_boundary_diff,
             "iterations": iterations, "native_material_day11": native_material(sub, case),
             "solver_runs": runs}
    return field, lines, check


def table_write(path, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def compare(case, field, line, base_field, base_line):
    psi_diff = np.abs(field[1:] - base_field[1:])
    line_diff = np.abs(line[1:] - base_line[1:])
    daily_head, daily_line = psi_diff.mean(axis=1), line_diff.mean(axis=1)
    ks, a, n = CASES[case]
    summary = {"case": case, "Ks_m_d": ks, "a_kPa": a, "n": n, "theta_r": .08,
               "pressure_head_mean_absolute_change_day11_m": float(daily_head[-1]),
               "phreatic_elevation_mean_absolute_change_day11_m": float(daily_line[-1]),
               "pressure_head_mean_absolute_change_days1to11_m": float(psi_diff.mean()),
               "phreatic_elevation_mean_absolute_change_days1to11_m": float(daily_line.mean())}
    daily = [{"case": case, "day": day, "reservoir_head_m": 145. + 2.7 * day,
              "pressure_head_mean_absolute_change_m": float(daily_head[day - 1]),
              "phreatic_elevation_mean_absolute_change_m": float(daily_line[day - 1])}
             for day in range(1, DAYS + 1)]
    return summary, daily


def check_drawdown_metrics(archive):
    original = pd.read_csv(archive / "report" / "hydraulic_sensitivity.csv").set_index("case")
    with np.load(archive / "references/vg_uniform/drawdown_2p7.npz") as baseline:
        z = baseline["z"]
        _, columns = vertical_columns(baseline["x"], z)
        base_field = baseline["psi"]
    base_line = phreatic_lines(base_field, z, columns)
    difference = 0.
    for case in original.index:
        with np.load(archive / "references" / case / "drawdown_2p7.npz") as run:
            field = run["psi"]
        line = phreatic_lines(field, z, columns)
        row, _ = compare(case, field, line, base_field, base_line)
        for key, value in row.items():
            if "mean_absolute_change" in key:
                difference = max(difference, abs(value - float(original.loc[case, key])))
    assert difference < 1e-12, difference
    return {"archived_summary_sha256": digest(archive / "report/hydraulic_sensitivity.csv"),
            "cases": len(original), "metrics_per_case": 4, "maximum_absolute_difference_m": difference}


def summarize(root, archive):
    source = root / "inputs/rise.xml"
    assert digest(source) == SOURCE_HASH
    grid = mesh(source)
    xs, columns = vertical_columns(grid[:, 1], grid[:, 2])
    out = root / "results"
    (out / "fields").mkdir(parents=True, exist_ok=True)
    summary, daily, audit = [], [], {}
    for case in CASES:
        field, line, audit[case] = extract(root, case, grid, columns, xs)
        if case == "vg_uniform":
            base_field, base_line = field, line
        else:
            row, by_day = compare(case, field, line, base_field, base_line)
            summary.append(row)
            daily.extend(by_day)
    issues = [(case, step, value["unconverged_nodes"]) for case, rec in audit.items()
              for step, value in rec["iterations"].items() if value["unconverged_nodes"]]
    report = {"source_sha256": SOURCE_HASH, "nodes": len(grid), "elements": 6400, "columns": len(xs),
              "transient_days_evaluated": list(range(1, DAYS + 1)), "convergence_exceptions": issues,
              "cases": audit}
    if archive:
        report["crosscheck_against_original_drawdown_table"] = check_drawdown_metrics(archive)
    save_json(out / "verification.json", report)
    table_write(out / "hydraulic_sensitivity.csv", summary)
    table_write(out / "hydraulic_sensitivity_daily.csv", daily)
    print(pd.DataFrame(summary).to_string(index=False))
    print("Convergence exceptions:", issues)
    if archive:
        print("Drawdown method cross-check:", report["crosscheck_against_original_drawdown_table"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=Path(__file__).parent, type=Path)
    parser.add_argument("--archive", type=Path, help="optional cross-check against original drawdown results")
    options = parser.parse_args()
    summarize(options.root, options.archive)
