"""Generate and audit SEEP/W rise reference fields for the three Table 6B materials."""
import argparse
import copy
import csv
import hashlib
import itertools
import json
import math
import os
import re
import shutil
import subprocess
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pandas as pd


ARCHIVE = Path(r"G:\UBZ\Journal of Hydrology\审稿意见11_非均质与水力参数敏感性_20261114")
SOLVER = Path(r"G:\Software\GEO-SLOPE\GeoStudio 8\Bin\GeoCmd.exe")
SOURCE_HASH = "f909c29c9d88d8c51d09323b8ce7ae85a58ba861672a17bbe1a249808f5ed493"
CASES = {"H0": ("vg_uniform_multirate", 0., "R11U"),
         "H1": ("heter_cv03", .3, "R11H1"), "H2": ("heter_cv06", .6, "R11H2")}
TRAIN_RATES = (1., 2., 3.)
VALIDATION_RATES = (1.5, 2.5)
TEST_RATE = 2.7
RATES = (TEST_RATE, *TRAIN_RATES, *VALIDATION_RATES)
STEADY = "initial_steady"
HYDRAULIC = "Functions/Material/Hydraulic"


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def save_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(f".{os.getpid()}.tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(path)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def canonical(el):
    return (el.tag, tuple(sorted(el.attrib.items())), (el.text or "").strip(),
            tuple(canonical(c) for c in el))


def name(rate):
    return f"rise_{float(rate):.1f}".replace(".", "p")


def days(rate):
    return math.floor(30 / rate + 1e-9)


def collect(root, source, archive):
    assert sha(source) == SOURCE_HASH
    inputs = root / "inputs"
    inputs.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, inputs / "rise.xml")
    shutil.copyfile(archive / "protocol/spatial_field.json", inputs / "spatial_field.json")
    shutil.copyfile(archive / "protocol/spatial_field_samples.npz", inputs / "drawdown_field_quadrature.npz")
    addins = read_json(archive / "protocol/addin_installation.json")["active_files"]
    for info in addins:
        path = Path(info["path"])
        assert path.is_file() and sha(path) == info["sha256"], path
    curves = {}
    for case, (group, cv, assembly) in CASES.items():
        origin = archive / "solver" / group / "reference.xml"
        functions = ET.parse(origin).find(HYDRAULIC)
        assert f"Assembly={assembly}," in functions.findtext("KFns/KFn/Function")
        retention = functions.findtext("VolWCFns/VolWCFn/Function")
        assert "ResWC=0.08," in retention and "SatWC=0.45," in retention
        path = inputs / (case + "_hydraulics.xml")
        ET.ElementTree(functions).write(path, encoding="utf-8", xml_declaration=True)
        curves[case] = {"CV": cv, "assembly": assembly, "drawdown_source": str(origin),
                        "drawdown_source_sha256": sha(origin), "curve_sha256": sha(path)}
    save_json(inputs / "provenance.json", {"rise_source": str(source), "rise_source_sha256": SOURCE_HASH,
              "spatial_field_sha256": sha(inputs / "spatial_field.json"), "hydraulic_functions": curves,
              "installed_addin_hashes_verified": addins})


def prepare(root, case):
    source = root / "inputs/rise.xml"
    assert sha(source) == SOURCE_HASH
    tree = ET.parse(source)
    original = copy.deepcopy(tree.getroot())
    project = tree.getroot()
    select = {"1": STEADY}
    by_id = {}
    for rate in RATES:
        a = project.find(f'Analyses/Analysis[Name="上升{rate:.1f}"]')
        assert a is not None
        aid = a.findtext("ID")
        select[aid] = name(rate)
        by_id[aid] = rate
        assert a.findtext("Method") == "Transient"
        assert a.findtext("ParentID") == "1" and a.findtext("InitialCondSource") == "Parent"
        assert int(a.findtext("TimeIncrements/Duration")) == days(rate)
        steps = a.findall("TimeIncrements/TimeSteps/TimeStep")
        assert [(int(s.get("ElapsedTime")), s.get("Step"), s.get("Save")) for s in steps] == [
            (day, "1", "true") for day in range(1, days(rate) + 1)]
    for section, idtag in (("Analyses", "ID"), ("Contexts", "AnalysisID"), ("SeepItems", "AnalysisID")):
        parent = project.find(section)
        for item in list(parent):
            aid = item.findtext(idtag)
            if aid not in select:
                parent.remove(item)
            elif section == "Analyses":
                item.find("Name").text = select[aid]
                item.find("ToSolve").text = "true"
        assert len(parent) == len(select)
        parent.set("Len", str(len(parent)))

    for section in ("Coordinates", "GeometryItems", "MeshItems", "BCs", "Functions/Boundary", "Materials"):
        assert canonical(project.find(section)) == canonical(original.find(section)), section
    for c in project.findall("Contexts/Context"):
        cid = c.findtext("AnalysisID")
        assert canonical(c) == canonical(original.find(f'Contexts/Context[AnalysisID="{cid}"]'))
        assert c.find("RegionUsesMaterials/RegionUsesMaterial").get("UsesID") == "1"
        entries = {b.get("ID"): b.get("Entry") for b in c.findall("GeometryUsesHydraulicBCs/GeometryUsesHydraulicBC")}
        assert entries["Lines-1"] == entries["Lines-3"] == "9" and entries["Lines-4"] == "11"
        boundary = project.find(f'BCs/BC[@ID="{entries["Lines-2"]}"]').get("Hydraulic")
        if cid in by_id:
            rate = by_id[cid]
            assert "Review=false" in boundary
            fn_id = re.search(r"HydBoundFnNum=(\d+),", boundary)[1]
            function = project.find(f'Functions/Boundary/Hydraulic/BoundFns/BoundFn[ID="{fn_id}"]')
            points = [(float(p.get("X")), float(p.get("Y"))) for p in function.findall("Points/Point")]
            assert points == [(0., 145.), (float(days(rate)), round(145 + rate * days(rate), 8))], (rate, points)
        else:
            assert "Value=145,BType=Head" in boundary
    field_curve = root / "inputs" / (case + "_hydraulics.xml")
    info = read_json(root / "inputs/provenance.json")["hydraulic_functions"][case]
    assert sha(field_curve) == info["curve_sha256"]
    native = project.find("Functions/Material")
    native.remove(native.find("Hydraulic"))
    native.append(ET.parse(field_curve).getroot())
    project.find("FileInfo").set("Title", "Table 6B rise | " + case)
    project.find("View/AnalysisLastViewed").text = name(TEST_RATE)
    if project.find("View/ContourTime") is not None:
        project.find("View/ContourTime").set("Analysis", name(TEST_RATE))
    folder = root / "solver" / case
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "reference.xml"
    model = ET.tostring(project, encoding="utf-8", xml_declaration=True)
    if path.exists():
        if path.read_bytes() != model:
            raise ValueError(f"Different project already present at {path}")
    else:
        path.write_bytes(model)
    return path


def solve(project, analysis, final_day, solver):
    folder = project.parent
    phase = folder / (analysis + "_run.json")
    last = folder / analysis / f"{final_day:03d}" / "node.csv"
    project_sha = sha(project)
    if phase.exists() and last.exists():
        info = read_json(phase)
        if info.get("project_sha256") == project_sha and info.get("returncode") == 0:
            return
    temp = folder / "temp"
    temp.mkdir(exist_ok=True)
    env = dict(os.environ, TEMP=str(temp), TMP=str(temp))
    cmd = [str(solver), str(project), analysis, "/solve", "/log:" + str(folder / (analysis + ".log"))]
    start = time.monotonic()
    print(f"{folder.name}/{analysis}: solving", flush=True)
    with (folder / (analysis + "_console.log")).open("wb") as log:
        res = subprocess.run(cmd, cwd=folder, env=env, stdout=log, stderr=subprocess.STDOUT,
                             creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    save_json(phase, {"analysis": analysis, "project_sha256": project_sha,
                     "returncode": res.returncode, "seconds": time.monotonic() - start})
    if res.returncode or not last.is_file():
        raise RuntimeError(f"{folder.name}/{analysis}: exit {res.returncode}, missing output {not last.is_file()}")


def mesh(root):
    xml = ET.parse(root / "inputs/rise.xml")
    elems = np.array([[int(i) for i in e.get("Node").split(",")] for e in xml.findall("MeshItems/Elements/EL")])
    used = set(elems.ravel())
    grid = np.array(sorted((int(v.get("ID")), float(v.get("X")), float(v.get("Y")))
                           for v in xml.findall("MeshItems/Nodes/N") if int(v.get("ID")) in used))
    assert grid.shape == (6601, 3) and elems.shape == (6400, 4)
    ids = {int(row[0]): i for i, row in enumerate(grid)}
    idx = np.array([[ids[i] for i in e] for e in elems])
    return grid, idx


def column_lines(field, grid):
    x, z = grid[:, 1:].T
    xs = np.unique(x)
    columns = np.array([ind[np.argsort(z[ind])] for xv in xs for ind in [np.flatnonzero(x == xv)]])
    assert columns.shape == (161, 41)
    ps = field[:, columns]
    crossing = (ps[:, :, :-1] >= 0) & (ps[:, :, 1:] < 0)
    if not crossing.any(axis=2).all():
        raise ValueError("No valid zero pressure head in at least one mesh column")
    top = crossing.shape[2] - 1 - crossing[:, :, ::-1].argmax(axis=2)
    loc = np.arange(len(xs))[None, :]
    low, high = columns[loc, top], columns[loc, top + 1]
    p0 = field[np.arange(len(field))[:, None], low]
    p1 = field[np.arange(len(field))[:, None], high]
    return xs, z[low] - p0 * (z[high] - z[low]) / (p1 - p0)


def nodes(path, grid):
    data = pd.read_csv(path, usecols=["Node", "TotalHead", "WaterFlux"]).set_index("Node")
    ids = grid[:, 0].astype(int)
    assert data.index.is_unique and set(data.index) == set(ids)
    head, flux = data.loc[ids].to_numpy().T
    assert np.isfinite(head).all() and not np.isinf(flux).any(), path
    return head, flux


def converged(path):
    data = pd.read_csv(path, usecols=["Iteration", "PressureHeadUnconvNodes"])
    return int(data.iloc[-1]["PressureHeadUnconvNodes"]), int(data.iloc[-1]["Iteration"])


def quadrature(grid, elems):
    a = 1 / math.sqrt(3)
    q = np.array([[-a, -a], [a, -a], [a, a], [-a, a]])
    signs = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])
    shapes = np.prod(1 + q[:, None, :] * signs[None, :, :], axis=2) / 4
    xz = np.einsum("qn,end->eqd", shapes, grid[elems][:, :, 1:])
    return shapes, xz


def spatial_factor(xz, definition, cv):
    f = definition
    level = f["levels"][str(cv)]
    probe = np.cos(xz @ np.array(f["wave_vectors"]).T + np.array(f["phases"])).sum(axis=-1)
    norm = (probe * math.sqrt(2 / len(f["phases"])) - f["g_mean"]) / f["g_std"]
    return np.exp(level["sigma"] * norm) / level["normalization"]


def material_check(root, path, pressure, grid, elems, case):
    df = pd.read_csv(path, usecols=["PoreWaterPressure", "XFinalConductivity", "VolWaterContent"])
    actual_pwp = df.PoreWaterPressure.to_numpy().reshape(-1, 4)
    shapes, xz = quadrature(grid, elems)
    expected_pwp = pressure[elems] @ shapes.T * 9.807
    perm = min(itertools.permutations(range(4)),
               key=lambda p: abs(expected_pwp[:, p] - actual_pwp).mean())
    pw_error = float(abs(expected_pwp[:, perm] - actual_pwp).max())
    assert len(df) == 25600 and pw_error < 2e-4, (path, pw_error)
    xz = xz[:, perm].reshape(-1, 2)
    with np.load(root / "inputs/drawdown_field_quadrature.npz") as sample:
        orig_xz = np.column_stack((sample["gauss_x"], sample["gauss_z"]))
        np.testing.assert_allclose(xz, orig_xz, atol=1e-10, rtol=0)
        weight = sample["gauss_weight"]
    cv = CASES[case][1]
    factor = spatial_factor(xz, read_json(root / "inputs/spatial_field.json"), cv)
    ks = .58 * factor
    mean = float(weight @ ks)
    observed_cv = float(np.sqrt(weight @ (ks - mean)**2) / mean)
    assert abs(mean - .58) < 1e-10 and abs(observed_cv - cv) < 1e-10
    s = np.maximum(-actual_pwp.ravel(), 0)
    se = 1 / np.sqrt(1 + (s / 10)**2)
    # Stable equivalent to 1 - s / sqrt(a**2+s**2).
    hyp = np.hypot(10., s)
    mualem = 100. / (hyp * (hyp + s))
    expected_k = ks * np.sqrt(se) * mualem**2
    err_k = float(abs(df.XFinalConductivity.to_numpy() / expected_k - 1).max())
    err_theta = float(abs(df.VolWaterContent.to_numpy() - (.08 + .37 * se)).mean())
    assert err_k < 1e-5 and err_theta < 1e-6, (path, err_k, err_theta)
    return {"gauss_points": len(df), "quadrature_pressure_max_error_kpa": pw_error, "gauss_permutation": perm,
            "Ks_area_mean": mean, "Ks_area_CV": observed_cv, "conductivity_max_relative_error": err_k,
            "water_content_mae": err_theta}


def extract(root, case, rate, steady, grid, elems, project):
    folder = project.parent
    analysis = folder / name(rate)
    x, z = grid[:, 1:].T
    errors, field = [], []
    for day in range(days(rate) + 1):
        p = analysis / f"{day:03d}"
        head, flux = nodes(p / "node.csv", grid)
        if day == 0:
            assert abs(head - steady).max() < 1e-6, (case, rate, "steady field")
        else:
            lake = 145 + rate * day
            assert abs(head[(x == 0) & (z < lake - 1e-7)] - lake).max() < 1e-6, (case, rate, day, "left")
            assert abs(head[x == 400] - 157).max() < 1e-6, (case, rate, day, "right")
            assert abs(flux[(x == 0) & (z > lake + 1e-7)]).max() < 1e-8, (case, rate, day, "exposed bank")
            count, iters = converged(p / "iteration.csv")
            if count:
                errors.append({"day": day, "nodes": count, "iterations": iters})
        field.append(head - z)
    field = np.asarray(field)
    profile_x, phreatic = column_lines(field, grid)
    audit = material_check(root, p / "gauss.csv", field[-1], grid, elems, case)
    output = root / "references" / case / (name(rate) + ".npz")
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, node_id=grid[:, 0].astype(int), x=x, z=z,
                        rate_m_d=rate, day=np.arange(len(field)), psi=field,
                        profile_x=profile_x, phreatic_elevation=phreatic)
    info = {"case": case, "rise_rate_m_d": rate, "days": len(field) - 1, "source_project": str(project),
            "source_project_sha256": sha(project), "array_sha256": sha(output),
            "boundary_and_day0_checks": "PASS", "unconverged": errors, **audit}
    save_json(output.with_suffix(".json"), info)
    if errors:
        print(f"{case}/{name(rate)}: unconverged steps {errors}", flush=True)
    else:
        print(f"{case}/{name(rate)}: checked {len(field) - 1} converged time steps", flush=True)
    return errors


def repair(root, case, rate, nominal, steady, grid, elems, solver):
    output = root / "references" / case / (name(rate) + ".npz")
    orig = read_json(output.with_suffix(".json"))
    assert orig["unconverged"] and rate != TEST_RATE
    backup = root / "references_nominal" / case
    backup.mkdir(parents=True, exist_ok=True)
    for p in (output, output.with_suffix(".json")):
        if not (backup / p.name).exists():
            shutil.copyfile(p, backup / p.name)

    for cap in (100, 250):
        project = ET.parse(nominal)
        settings = project.getroot().find(f'Analyses/Analysis[Name="{name(rate)}"]/Convergence')
        option = settings.find("MaxConvIterations")
        if option is None:
            option = ET.SubElement(settings, "MaxConvIterations")
        option.text = str(cap)
        folder = root / f"solver_cap{cap}" / case / name(rate)
        folder.mkdir(parents=True, exist_ok=True)
        trial = folder / "reference.xml"
        project.write(trial, encoding="utf-8", xml_declaration=True)
        solve(trial, STEADY, 1, solver)
        fields = folder / STEADY / "001"
        assert converged(fields / "iteration.csv")[0] == 0
        new_steady = nodes(fields / "node.csv", grid)[0]
        np.testing.assert_allclose(new_steady, steady, atol=1e-6, rtol=0)
        solve(trial, name(rate), days(rate), solver)
        flags = extract(root, case, rate, new_steady, grid, elems, trial)
        resolved = read_json(output.with_suffix(".json"))
        initial_bad_day = min(item["day"] for item in orig["unconverged"])
        with np.load(backup / output.name) as base, np.load(output) as updated:
            difference = float(abs(base["psi"][:initial_bad_day] - updated["psi"][:initial_bad_day]).max())
        resolved.update(restored_from_unconverged_nominal=orig["unconverged"],
                        maximum_nonlinear_iterations=cap, converged_days_before_first_flag_max_diff_m=difference)
        save_json(output.with_suffix(".json"), resolved)
        if not flags:
            return
    raise RuntimeError(f"{case}/{name(rate)} failed to converge with higher iteration caps: {flags}")


def compute_geo_differences(root, dense_control=None):
    field = {}
    for case in CASES:
        path = root / "references" / case / "rise_2p7.npz"
        assert not read_json(path.with_suffix(".json"))["unconverged"]
        with np.load(path) as d:
            field[case] = (d["psi"], d["phreatic_elevation"])
    base_p, base_z = field["H0"]
    if dense_control:
        with np.load(dense_control) as d:
            delta = float(abs(base_p - d["psi"]).mean())
        assert delta < .001, delta
        save_json(root / "references/H0/dense_table_comparison.json", {"rise_2p7_pressure_mae_m": delta,
                  "analysis": "Rise analytic VG-Mualem add-in vs Table 6A 501-point dense VG table"})
    rows = []
    for case, (p, z) in field.items():
        rows.append({"case": case, "CV_Ks": CASES[case][1],
                     "pressure_head_GeoStudio_difference_day11_m": float(abs(p[-1] - base_p[-1]).mean()),
                     "phreatic_line_GeoStudio_difference_day11_m": float(abs(z[-1] - base_z[-1]).mean()),
                     "pressure_head_GeoStudio_difference_day1to11_m": float(abs(p[1:] - base_p[1:]).mean()),
                     "phreatic_line_GeoStudio_difference_day1to11_m": float(abs(z[1:] - base_z[1:]).mean())})
    res = root / "results"
    res.mkdir(exist_ok=True)
    with (res / "geostudio_rise27.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(pd.DataFrame(rows).to_string(index=False), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--source", type=Path)
    p.add_argument("--archive", type=Path, default=ARCHIVE)
    p.add_argument("--solver", type=Path, default=SOLVER)
    p.add_argument("--dense-control", type=Path)
    p.add_argument("--mode", choices=("test", "training", "all", "repair"), default="all")
    p.add_argument("--repair-case", choices=list(CASES))
    p.add_argument("--repair-rate", type=float, choices=TRAIN_RATES + VALIDATION_RATES)
    args = p.parse_args()
    if args.source:
        collect(args.root, args.source, args.archive)
    grid, elems = mesh(args.root)
    project = {case: prepare(args.root, case) for case in CASES}
    steady = {}
    for case, path in project.items():
        solve(path, STEADY, 1, args.solver)
        sd = path.parent / STEADY / "001"
        assert converged(sd / "iteration.csv")[0] == 0
        steady[case] = nodes(sd / "node.csv", grid)[0]
    unresolved = {}
    if args.mode == "repair":
        cases = [args.repair_case] if args.repair_case else CASES
        rates = [args.repair_rate] if args.repair_rate else TRAIN_RATES + VALIDATION_RATES
        for rate in rates:
            for case in cases:
                ref = args.root / "references" / case / (name(rate) + ".json")
                if read_json(ref)["unconverged"]:
                    repair(args.root, case, rate, project[case], steady[case], grid, elems, args.solver)
        return
    for rate_set in ((TEST_RATE,), TRAIN_RATES + VALIDATION_RATES):
        if args.mode == "test" and rate_set != (TEST_RATE,) or args.mode == "training" and rate_set == (TEST_RATE,):
            continue
        for rate in rate_set:
            for case, path in project.items():
                solve(path, name(rate), days(rate), args.solver)
                flags = extract(args.root, case, rate, steady[case], grid, elems, path)
                if flags:
                    unresolved[f"{case}/{name(rate)}"] = flags
        if rate_set == (TEST_RATE,):
            compute_geo_differences(args.root, args.dense_control)
    if unresolved:
        raise RuntimeError(f"Unconverged native references: {unresolved}")


if __name__ == "__main__":
    main()
