"""Append three rise-case SLOPE/W comparisons using existing hydraulic inputs.

All outputs are confined to this new directory. Source SEEP/W results, HIC
weights, and the completed drawdown calculations are read-only.
"""
from __future__ import annotations

import argparse
import ast
import copy
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
from datetime import datetime, timezone
import xml.etree.ElementTree as ET
import zipfile

os.environ.setdefault("MPLBACKEND", "Agg")
sys.dont_write_bytecode = True
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np
import pandas as pd
import torch

OUT = Path(__file__).resolve().parent
PREVIOUS = OUT.parent / "revised_interface_farfield"
GEO_DIR = Path(r"G:\Software\Pycharm\Project1\提交版程序\预测结果时间\GeoStudio批量结果_30m_40工况\上升")
GEO = GEO_DIR / "rise.xml"
SRC = Path(r"G:\Software\Pycharm\Project1\最终确定程序包_20260721\HIC-iPINN_正式训练程序\上升_HIC-iPINN_正式训练.py")
CKPT = Path(r"G:\Software\Pycharm\Project1\提交版程序\上升\checkpoints111111\best_route1.pt")
IC_CKPT = Path(r"G:\Software\Pycharm\Project1\3.24上升\修改VG函数\初始浸润场\steady_init_t0_fullLeftzubnzgg.pt")
SYNC = Path(r"G:\UBZ\Journal of Hydrology\模型边界修改后_版本同步_20261114")
CACHED_PREDICTION = SYNC / "results/extrapolation_three_scored_cases/predictions/rise_5.5_day5/hic/prediction.npz"
SOLVER = Path(r"G:\Software\GEO-SLOPE\GeoStudio 8\Bin\GeoCmd.exe")
RATES = (0.8, 2.7, 4.7)
GAMMA, GW, PHI, CI = 18.5, 9.807, 15.0, 0.0
K0 = 1 - math.sin(math.radians(PHI))
RIGHT_HEAD, LEFT_INITIAL = 157.0, 145.0
BASE_LEFT, BASE_RIGHT, TOP, WIDTH = 120.0, 136.06566, 220.0, 400.0
EPSILON = 0.0001


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(2**20), b""):
            h.update(b)
    return h.hexdigest()


def save(name, data):
    (OUT / name).write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def read(name):
    return json.loads((OUT / name).read_text(encoding="utf-8"))


def progress(stage, **extra):
    data = dict(stage=stage, updated_UTC=datetime.now(timezone.utc).isoformat(), **extra)
    save("progress.json", data)
    print(json.dumps(data, ensure_ascii=False), flush=True)


def records(obj):
    if isinstance(obj, dict):
        yield obj
        for v in obj.values():
            yield from records(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from records(v)


def verify_hashes(hashes):
    for p, expected in hashes.items():
        assert sha(p) == expected, f"Input changed: {p}"


def mesh(root):
    elements = list(root.find("MeshItems/Elements"))
    assert len(elements) == 6400 and all(len(e.get("Node").split(",")) == 4 for e in elements)
    active = {int(i) for e in elements for i in e.get("Node").split(",")}
    nodes = pd.DataFrame([dict(node_id=int(n.get("ID")), x_m=float(n.get("X")), z_m=float(n.get("Y")))
                          for n in root.find("MeshItems/Nodes") if int(n.get("ID")) in active])
    nodes = nodes.sort_values(["x_m", "z_m"]).reset_index(drop=True)
    assert len(nodes) == 6601 and nodes.node_id.is_unique
    x = nodes.x_m.to_numpy().reshape(161, 41)
    z = nodes.z_m.to_numpy().reshape(161, 41)
    assert np.allclose(x, np.arange(161)[:, None] * 2.5, atol=1e-10)
    assert np.allclose(z[:, 0], BASE_LEFT + (BASE_RIGHT-BASE_LEFT)*x[:, 0]/WIDTH, atol=1e-4)
    assert np.allclose(z[:, -1], TOP)
    return nodes


def load_prediction_model():
    torch.set_num_threads(1)
    # Importing as a module skips the original training/export main entry point.
    # The only source top-level input load is the frozen initial-field checkpoint.
    load = torch.load
    def trusted_local_load(*args, **kwargs):
        kwargs.setdefault("weights_only", False)
        return load(*args, **kwargs)
    torch.load = trusted_local_load
    try:
        spec = importlib.util.spec_from_file_location("original_hic_rise_readonly", SRC)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
    finally:
        torch.load = load
    assert module.VG == dict(theta_s=0.45, theta_r=0.08, a_kpa=10.0, n=2.0, m=0.5, Ks=0.58)
    assert module.H2 == RIGHT_HEAD and module.H_START == LEFT_INITIAL
    assert Path(module.STEADY_CKPT_PATH) == IC_CKPT
    ck = load(CKPT, map_location=module.device, weights_only=False)
    model = module.PINN_SpaceTime(width=128, depth=6, t0=0.0, t1=float(module.T_MAX),
                                  g_mode="exp", g_tau=1.0, zero_init_last=True).to(module.device)
    model.load_state_dict(ck["model_state"], strict=True)
    model.eval()
    model.requires_grad_(False)
    return module, model, ck


def predict(module, model, x, z, day, rate):
    values = []
    with torch.inference_mode():
        for start in range(0, len(x), 4096):
            xx = torch.as_tensor(x[start:start+4096], dtype=torch.float32, device=module.device).reshape(-1, 1)
            zz = torch.as_tensor(z[start:start+4096], dtype=torch.float32, device=module.device).reshape(-1, 1)
            tt, vv = torch.full_like(xx, float(day)), torch.full_like(xx, float(rate))
            values.append(model(xx, zz, tt, vv).cpu().numpy().reshape(-1))
    return np.concatenate(values).astype(float)


def verify_hydraulic_parameters(root):
    wc = root.findtext("Functions/Material/Hydraulic/VolWCFns/VolWCFn/Function")
    assert all(s in wc for s in ["SatWC=0.45", "ResWC=0.08", "A=10", "N=2"])
    tree = ast.parse(SRC.read_text(encoding="utf-8-sig"))
    vals = {}
    for n in tree.body:
        if isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name):
            if n.targets[0].id in ("_GEO_K_TABLE_SUCTION_KPA", "_GEO_K_TABLE_MPD"):
                vals[n.targets[0].id] = np.array(ast.literal_eval(n.value.args[0]), dtype=float)
    x, y = vals["_GEO_K_TABLE_SUCTION_KPA"], vals["_GEO_K_TABLE_MPD"]
    count = 0
    for p in root.find("Functions/Material/Hydraulic/KFns/KFn/Points"):
        if p.get("X") and p.get("Y"):
            a, b = float(p.get("X")), float(p.get("Y"))
            j = np.argmin(abs(x-a))
            assert abs(x[j]-a) < 1e-8 and np.isclose(y[j], b, rtol=1e-12, atol=1e-15)
            count += 1
    assert count == 20 and y[0] == 0.58
    bcs = {b.get("ID"): b.get("Hydraulic") for b in root.find("BCs")}
    assert "Value=157," in bcs["11"] and "Value=145," in bcs["10"]
    for name in ["稳态"] + [f"上升{r:.1f}" for r in RATES]:
        a = next(a for a in root.find("Analyses") if a.findtext("Name") == name)
        c = next(c for c in root.find("Contexts") if c.findtext("AnalysisID") == a.findtext("ID"))
        uses = {b.get("ID"): b.get("Entry") for b in c.find("GeometryUsesHydraulicBCs")}
        assert uses["Lines-4"] == "11" and uses["Lines-1"] == uses["Lines-3"] == "9"
        if name != "稳态":
            assert a.findtext("InitialCondSource") == "Parent" and a.findtext("ParentID") == "1"
    return dict(active_water_content_function=wc, Ks_m_d=0.58, original_K_knots_matched=count,
                theta_r=0.08, right_total_head_m=RIGHT_HEAD,
                K_table_recomputed=False, reference_fields_recomputed=False,
                historical_K_estimator_metadata=root.findtext("Functions/Material/Hydraulic/KFns/KFn/Estimate"),
                metadata_note="The legacy estimator contains ResWC=0.18. The active water-content law is ResWC=0.08; existing solved data and the stored K table are reused without regeneration.")


def prepare():
    assert not list((OUT / "paired_hydraulic_inputs").glob("*.npz")), "Preparation already exists; use --stage solve."
    progress("checking_original_sources")
    sync_records = list(records(json.loads((SYNC / "version_manifest.json").read_text(encoding="utf-8"))))
    for label, p in [("rise/hic source", SRC), ("rise/hic checkpoint", CKPT), ("rise/hic initial_checkpoint", IC_CKPT)]:
        record = next(r for r in sync_records if r.get("label") == label)
        assert sha(p) == record["expected_sha256"], label
    # Protect both the original hydraulic inputs and all files in the completed
    # drawdown result directory, including its native project and solver exports.
    protected = json.loads((PREVIOUS / "frozen_input_hashes.json").read_text(encoding="utf-8"))
    for p in PREVIOUS.rglob("*"):
        if p.is_file():
            protected[str(p)] = sha(p)
    for p in [GEO, SRC, CKPT, IC_CKPT, CACHED_PREDICTION, SYNC / "version_manifest.json"]:
        protected[str(p)] = sha(p)
    for rate in RATES:
        folder = GEO_DIR / f"上升{rate:.1f}"
        for p in [folder / "rise.xml", folder / "time.csv"]:
            protected[str(p)] = sha(p)
        assert sha(folder / "rise.xml") == sha(GEO)
        for day in range(int(np.floor(30/rate+1e-8))+1):
            p = folder / f"{day:03d}" / "node.csv"
            protected[str(p)] = sha(p)
    verify_hashes(protected)
    save("protected_original_hashes.json", protected)
    root = ET.parse(GEO).getroot()
    audit = verify_hydraulic_parameters(root)
    nodes = mesh(root)
    old_nodes = mesh(ET.parse(Path(json.loads((PREVIOUS / "hydraulic_version_verification.json").read_text(encoding="utf-8"))["GeoStudio_project"])).getroot())
    assert np.allclose(nodes[["x_m", "z_m"]], old_nodes[["x_m", "z_m"]], atol=1e-8)
    module, model, ck = load_prediction_model()
    cached = np.load(CACHED_PREDICTION)
    reproduced = predict(module, model, cached["x"], cached["z"], 5, 5.5)
    reproduced_mae = float(np.mean(abs(reproduced-cached["predicted_psi"])))
    assert np.allclose(reproduced, cached["predicted_psi"], atol=2e-4, rtol=1e-6), reproduced_mae
    audit.update(HIC_source=str(SRC), HIC_checkpoint=str(CKPT), initial_checkpoint=str(IC_CKPT),
                 HIC_checkpoint_epoch=int(ck["epoch"]), HIC_retrained=False,
                 HIC_g_mode="exp", HIC_g_tau_constructor=1.0, effective_normalized_gate_scale=0.12,
                 cached_prediction_reproduction_MAE_m=reproduced_mae,
                 mesh_nodes=6601, quadrilateral_elements=6400, basal_nodes=161,
                 rise_and_drawdown_mesh_coordinates_match=True)
    (OUT / "paired_hydraulic_inputs").mkdir(exist_ok=True)
    rows, cases = [], []
    convergence_flags = []
    x, z = nodes.x_m.to_numpy(), nodes.z_m.to_numpy()
    initial_geo = None
    for rate in RATES:
        days = np.arange(int(np.floor(30/rate+1e-8))+1)
        folder = GEO_DIR / f"上升{rate:.1f}"
        times = pd.read_csv(folder / "time.csv")
        assert np.array_equal(times.Step, days[1:]) and np.array_equal(times.Time, days[1:])
        for row in times[times.PressureHeadUnconvNodes != 0].itertuples():
            convergence_flags.append(dict(rate_m_d=rate, day=int(row.Time),
                                          reported_unconverged_nodes=int(row.PressureHeadUnconvNodes)))
        reference, prediction = [], []
        for day in days:
            path = folder / f"{day:03d}" / "node.csv"
            table = pd.read_csv(path).set_index("Node").loc[nodes.node_id]
            total_head = table.TotalHead.to_numpy(dtype=float)
            psi = total_head-z
            assert np.isfinite(psi).all()
            level = LEFT_INITIAL + rate*day
            wet_left = (x == 0) & (z < level-1e-3)
            assert np.allclose(total_head[wet_left], level, atol=1e-5, rtol=0)
            assert np.allclose(total_head[x == WIDTH], RIGHT_HEAD, atol=1e-5, rtol=0)
            pred = predict(module, model, x, z, int(day), rate)
            assert np.isfinite(pred).all() and (psi[::41] > 0).all() and (pred[::41] > 0).all()
            assert np.allclose(pred[x == WIDTH]+z[x == WIDTH], RIGHT_HEAD, atol=2e-5, rtol=0)
            if day == 0:
                if initial_geo is None:
                    initial_geo = psi
                else:
                    assert np.array_equal(psi, initial_geo)
            reference.append(psi)
            prediction.append(pred)
            rows.append(dict(rate_m_d=rate, day=int(day), reservoir_level_m=float(level),
                             GeoStudio_node_file=str(path), GeoStudio_node_sha256=sha(path),
                             pressure_head_MAE_m=float(np.mean(abs(pred-psi))),
                             basal_pressure_head_MAE_m=float(np.mean(abs(pred[::41]-psi[::41]))),
                             basal_final_iteration_head_change_MAE_m=float(np.mean(abs(table.PressureHeadDelta.to_numpy()[::41])))))
        reference, prediction = np.asarray(reference), np.asarray(prediction)
        path = OUT / "paired_hydraulic_inputs" / f"rise_{str(rate).replace('.', 'p')}_paired.npz"
        np.savez_compressed(path, node_id=nodes.node_id.to_numpy(), x_m=x, z_m=z, day=days,
                            rate_m_d=rate, reservoir_level_m=LEFT_INITIAL+rate*days,
                            GeoStudio_pressure_head_m=reference, HIC_iPINN_pressure_head_m=prediction)
        endpoint = nodes.copy()
        endpoint["day"] = days[-1]
        endpoint["GeoStudio_pressure_head_m"] = reference[-1]
        endpoint["HIC_iPINN_pressure_head_m"] = prediction[-1]
        endpoint.to_csv(path.with_name(path.stem+"_final_day.csv"), index=False, encoding="utf-8-sig")
        cases.append(dict(rate_m_d=rate, snapshots=len(days), final_day=int(days[-1]), paired_input=str(path), sha256=sha(path)))
        progress("hydraulic_pair_prepared", rate_m_d=rate, snapshots=len(days))
    assert len(rows) == 57 and sum(r["day"] > 0 for r in rows) == 54
    save("snapshot_manifest.json", rows)
    save("paired_input_manifest.json", cases)
    audit["original_reference_convergence_flags"] = convergence_flags
    audit["reference_convergence_note"] = "The original 0.8 m/d Day 11 export reports three unconverged nodes. Existing fields are preserved; a separate numerical diagnostic is retained alongside the results."
    save("hydraulic_version_verification.json", audit)
    verify_hashes(protected)
    progress("hydraulic_inputs_verified", cases=3, snapshots=57, originals_unchanged=True)


def elem(parent, tag, value=None, **attrs):
    node = ET.SubElement(parent, tag, attrs)
    if value is not None:
        node.text = str(value)
    return node


def boundary_forces(level):
    pl = .5*GW*max(level-BASE_LEFT, 0)**2
    pr = .5*GW*(RIGHT_HEAD-BASE_RIGHT)**2
    def effective(z):
        return K0*(GAMMA*(TOP-z)-GW*max(RIGHT_HEAD-z, 0))
    force = moment = 0.0
    for lo, hi in [(BASE_RIGHT, RIGHT_HEAD), (RIGHT_HEAD, TOP)]:
        mid = (lo+hi)/2
        force += (hi-lo)*(effective(lo)+effective(hi))/2
        moment += (hi-lo)*(lo*effective(lo)+4*mid*effective(mid)+hi*effective(hi))/6
    return dict(left_water_force_kN_m=pl, right_water_force_kN_m=pr,
                right_effective_earth_force_kN_m=force, right_total_force_kN_m=force+pr,
                prescribed_X_leftward_kN_m=force+pr-pl,
                left_water_centroid_z_m=BASE_LEFT+(level-BASE_LEFT)/3,
                right_water_centroid_z_m=BASE_RIGHT+(RIGHT_HEAD-BASE_RIGHT)/3,
                right_earth_centroid_z_m=moment/force)


def exact(p, field, idx):
    x, z = p["x_m"][::41], p["z_m"][::41]
    h = p[field+"_pressure_head_m"][idx, ::41]
    a = np.arctan((z[-1]-z[0])/WIDTH)
    weight = GAMMA*WIDTH*(TOP-(z[0]+z[-1])/2)
    uplift = GW*np.trapezoid(h, x)/np.cos(a)
    b = boundary_forces(float(p["reservoir_level_m"][idx]))
    net = b["prescribed_X_leftward_kN_m"]
    normal_effective = weight*np.cos(a)-net*np.sin(a)-uplift
    driving = weight*np.sin(a)+net*np.cos(a)
    resistance = CI*WIDTH/np.cos(a)+normal_effective*np.tan(np.deg2rad(PHI))
    assert normal_effective > 0 and driving > 0
    return dict(FoS_exact_plane=float(resistance/driving), W_kN_m=float(weight), U_kN_m=float(uplift),
                normal_effective_kN_m=float(normal_effective), driving_force_kN_m=float(driving),
                basal_head_min_m=float(h.min()), **b)


def make_batch(root, datasets):
    batch = ET.Element("GSIData", Version="8.15")
    batch.append(copy.deepcopy(root.find("FileInfo")))
    batch.find("FileInfo").set("Title", "Three rise cases - prescribed basal interface - right head 157 m")
    analyses = elem(batch, "Analyses")
    contexts = elem(batch, "Contexts")
    for tag in ["Coordinates", "GeometryItems", "Materials", "Functions"]:
        batch.append(copy.deepcopy(root.find(tag)))
    for point in batch.find("GeometryItems/Points"):
        if point.get("ID") == "1":
            point.set("X", str(WIDTH-EPSILON))
        if point.get("ID") == "2":
            point.set("X", str(EPSILON))
    assert len(batch.find("Materials")) == 1
    material = batch.find("Materials")[0]
    material.find("Name").text = "Prescribed rough unbonded interface equivalent"
    sm = material.find("SlopeModel")
    if sm is None:
        sm = elem(material, "SlopeModel")
    sm.text = "MohrCoulomb"
    stress = material.find("StressStrain")
    if stress is None:
        stress = elem(material, "StressStrain")
    for key, value in [("UnitWeight", GAMMA), ("CohesionPrime", CI), ("PhiPrime", PHI), ("UnsatPhiB", 0)]:
        n = stress.find(key)
        if n is None:
            n = elem(stress, key)
        n.text = str(value)
    slopes, waters = elem(batch, "SlopeItems"), elem(batch, "WaterItems")
    cases = []
    for rate in RATES:
        p = datasets[rate]
        for idx, day in enumerate(p["day"]):
            for field in ["GeoStudio", "HIC_iPINN"]:
                ident = len(cases)+1
                name = f"R{str(rate).replace('.', 'p')}_day{int(day):02d}_{field}"
                a = elem(analyses, "Analysis")
                for k, v in [("ID", ident), ("Name", name), ("Kind", "SLOPE/W"), ("Method", "Janbu"),
                             ("ToSolve", "true"), ("NumSlices", 160), ("SlipSurfaceOption", "FullySpecified"),
                             ("SlipDirection", "RightToLeft"), ("SlopePWPCondSource", "PiezoLine")]:
                    elem(a, k, v)
                elem(elem(elem(a, "TimeIncrements"), "TimeSteps", Len="1"), "TimeStep", Save="true")
                cx = elem(contexts, "Context")
                elem(cx, "AnalysisID", ident)
                elem(cx, "IsDefined", "true")
                elem(elem(cx, "RegionUsesMaterials", Len="1"), "RegionUsesMaterial", ID="1", UsesID="1")
                si = elem(slopes, "SlopeItem")
                elem(si, "AnalysisID", ident)
                entry = elem(si, "Entry")
                elem(entry, "SlipSurfaceLimit", XLeft="0", YLeft="120", XRight="400", YRight="136.06566")
                points = elem(entry, "DataPoints", Len="165")
                for j, xx, yy in [(1,-1,119.95983585),(2,0,120),(3,400,136.06566),(4,401,136.10582415)]:
                    elem(points, "DataPoint", Number=str(j), X=str(xx), Y=str(yy))
                sf = elem(elem(entry, "FullySpecifiedSlipSurfaces", Len="1"), "FullySpecifiedSlipSurface")
                elem(sf, "ID", 1)
                slippoints = elem(sf, "DataPoints", Len="4")
                for j in range(1,5):
                    elem(slippoints, "DataPoint", j)
                pl = elem(elem(entry, "PiezometricLines", Len="1"), "PiezometricLine")
                elem(pl, "ID", 1)
                pp = elem(pl, "DataPoints", Len="161")
                heads = p[field+"_pressure_head_m"][idx, ::41] + p["z_m"][::41]
                for j, (xx, hh) in enumerate(zip(p["x_m"][::41], heads), 5):
                    elem(points, "DataPoint", Number=str(j), X=f"{xx:.12g}", Y=f"{hh:.12g}")
                    elem(pp, "DataPoint", j)
                elem(elem(entry, "MaterialUsesPiezs", Len="1"), "MaterialUsesPiez", ID="1", UsesID="1")
                wi = elem(waters, "WaterItem")
                elem(wi, "AnalysisID", ident)
                we = elem(wi, "Entry")
                elem(elem(we, "ResultInputInfo"), "Option", "PiezoLine")
                elem(we, "UnitWaterWeight", GW)
                cases.append(dict(analysis_id=ident, name=name, rate_m_d=rate, day=int(day), field=field,
                                  right_head_m=RIGHT_HEAD, reservoir_level_m=float(p["reservoir_level_m"][idx]),
                                  **exact(p, field, idx)))
    for n in [analyses, contexts, slopes, waters]:
        n.set("Len", str(len(cases)))
    assert len(cases) == 114
    return batch, cases


def add_point(entry, x, z, fx, fy):
    points = entry.find("DataPoints")
    number = len(points)+1
    elem(points, "DataPoint", Number=str(number), X=f"{x:.12g}", Y=f"{z:.12g}")
    points.set("Len", str(number))
    loads = entry.find("LineLoadPoints")
    if loads is None:
        loads = elem(entry, "LineLoadPoints", Len="0")
    load = elem(loads, "LineLoadPoint", ID=str(number))
    elem(load, "LineLoad", Value=f"{np.hypot(fx,fy):.14g}", Direction=f"{np.rad2deg(np.arctan2(fy,fx))%360:.14g}")
    loads.set("Len", str(len(loads)))


def solve():
    protected = read("protected_original_hashes.json")
    verify_hashes(protected)
    diagnostic_path = OUT / "reference_timestep_check_0p8/diagnostic_summary.json"
    diagnostic = json.loads(diagnostic_path.read_text(encoding="utf-8"))
    assert diagnostic["solver_returncode"] == 0 and not diagnostic["diagnostic_unconverged_steps"]
    for item in read("paired_input_manifest.json"):
        assert sha(item["paired_input"]) == item["sha256"]
    assert not (OUT / "slopew").exists(), "Native solver output already exists; retain it before a rerun."
    run = OUT / "slopew"
    run.mkdir()
    protocol = json.loads((PREVIOUS / "calculation_protocol.json").read_text(encoding="utf-8"))
    protocol.update(declared_before_calculation_UTC=datetime.now(timezone.utc).isoformat(),
                    scenario="reservoir rise", rates_m_d=list(RATES),
                    source_drawdown_protocol=str(PREVIOUS / "calculation_protocol.json"),
                    left_total_head="145 + rate * day (m)", right_total_head_m=RIGHT_HEAD,
                    reference_only=True, sensitivity_scope="No additional strength variants in this extension.")
    protocol.pop("declared_before_recalculation_UTC", None)
    protocol["right_boundary"]["effective_lateral_stress"] = "K0*(18.5*(220-z)-9.807*max(157-z,0))"
    protocol["right_boundary"]["total_lateral_stress"] = "effective_lateral_stress + 9.807*max(157-z,0)"
    protocol["variants"] = [protocol["variants"][0]]
    protocol["hydraulic_invariants"]["active_function"] = read("hydraulic_version_verification.json")["active_water_content_function"]
    protocol["original_reference_quality_flag"] = read("hydraulic_version_verification.json")["original_reference_convergence_flags"]
    protocol["separate_time_step_diagnostic"] = dict(path=str(diagnostic_path), original_reference_replaced=False,
                                                     diagnostic_time_step_d=0.5,
                                                     transient_FoS_MAD=diagnostic["transient_FoS_MAD"])
    save("calculation_protocol.json", protocol)
    datasets = {r: np.load(OUT / "paired_hydraulic_inputs" / f"rise_{str(r).replace('.', 'p')}_paired.npz") for r in RATES}
    batch, cases = make_batch(ET.parse(GEO).getroot(), datasets)
    model_path = run / "rise_interface_farfield.xml"
    def write_model():
        ET.indent(batch, space="  ")
        ET.ElementTree(batch).write(model_path, encoding="utf-8", xml_declaration=True)
    timings = []
    def native(log):
        started = time.monotonic()
        with (run / log).open("wb") as output:
            result = subprocess.run([str(SOLVER), str(model_path), "/solve"], cwd=run,
                                    stdout=output, stderr=subprocess.STDOUT, creationflags=0x08000000)
        timings.append(dict(log=log, elapsed_seconds=time.monotonic()-started, returncode=result.returncode))
        assert result.returncode == 0, f"GeoCmd failed: {run/log}"
    write_model()
    save("analysis_manifest.json", cases)
    progress("native_SLOPEW_automatic_water_diagnostic", analyses=len(cases))
    native("automatic_ponding_diagnostic.log")
    loads = []
    for case in cases:
        s = pd.read_csv(run / case["name"] / "001/slice_1.csv")
        left, right = s[s.X < 200], s[s.X >= 200]
        entry = batch.find("SlopeItems")[case["analysis_id"]-1].find("Entry")
        lx = -case["left_water_force_kN_m"]-float(left.XSurchargeForce.sum())
        ly = -float(left.YSurchargeForce.sum())
        rx = case["right_water_force_kN_m"]-float(right.XSurchargeForce.sum())
        ry = -float(right.YSurchargeForce.sum())
        add_point(entry, 1.25, case["left_water_centroid_z_m"], lx, ly)
        add_point(entry, 398.75, case["right_water_centroid_z_m"], rx, ry)
        add_point(entry, 398.75, case["right_earth_centroid_z_m"], case["right_effective_earth_force_kN_m"], 0)
        loads.append(dict(analysis=case["name"], left_water_correction_X=lx, left_water_correction_Y=ly,
                          right_water_correction_X=rx, right_water_correction_Y=ry,
                          right_effective_earth_force_kN_m=case["right_effective_earth_force_kN_m"]))
    save("prescribed_boundary_loads.json", loads)
    write_model()
    progress("native_SLOPEW_prescribed_boundaries", analyses=len(cases), right_head_m=157)
    native("solver_console.log")
    rows = []
    progress("verifying_FoS_pressure_transfer_and_force_balance")
    for case in cases:
        folder = run / case["name"] / "001"
        f, s = pd.read_csv(folder / "slip_surface.csv"), pd.read_csv(folder / "slice_1.csv")
        fos = float(f.SlipFOS.iloc[0])
        assert 0 < fos < 100 and len(f) == 1
        p = datasets[case["rate_m_d"]]
        idx = int(np.flatnonzero(p["day"] == case["day"])[0])
        h = p[case["field"]+"_pressure_head_m"][idx, ::41]
        expected_pwp = GW*np.interp(s.X, p["x_m"][::41], h)
        assert np.allclose(s.PoreWaterPressure, expected_pwp, atol=.001, rtol=0), case["name"]
        extx = float((s.XSurchargeForce+s.XPointForce).sum())
        exty = float((s.YSurchargeForce+s.YPointForce).sum())
        assert abs(extx-case["prescribed_X_leftward_kN_m"]) < .02
        assert abs(exty) < 1e-6
        for subset, target in [(s[s.X < 200], -case["left_water_force_kN_m"]),
                               (s[s.X >= 200], case["right_total_force_kN_m"])]:
            assert abs(float((subset.XSurchargeForce+subset.XPointForce).sum())-target) < .02
        err = abs(fos-case["FoS_exact_plane"])
        assert err < 2e-5, (case["name"], fos, case["FoS_exact_plane"])
        assert np.isfinite(s.NormalEffectiveStress).all() and (s.NormalEffectiveStress > 0).all()
        assert np.allclose(s.CohesiveStrength, CI, atol=1e-7)
        assert np.allclose(s.FrictionalStrength, s.NormalEffectiveStress*np.tan(np.deg2rad(PHI)), rtol=1e-6, atol=1e-6)
        rows.append(dict(**case, FoS_SLOPEW=fos, absolute_solver_check_difference=err,
                         pwp_transfer_MAE_kPa=float(np.mean(abs(s.PoreWaterPressure-expected_pwp))),
                         exterior_X_kN_m=extx, exterior_Y_kN_m=exty, slices_actual=len(s)))
    results = pd.DataFrame(rows)
    results.to_csv(OUT / "slopew_all_results.csv", index=False, encoding="utf-8-sig")
    paired = results.pivot(index=["rate_m_d", "day", "reservoir_level_m"], columns="field", values="FoS_SLOPEW").reset_index()
    paired.columns.name = None
    paired["absolute_difference"] = abs(paired.HIC_iPINN-paired.GeoStudio)
    paired["relative_difference_percent"] = 100*paired.absolute_difference/paired.GeoStudio
    paired.to_csv(OUT / "factor_of_safety_timeseries.csv", index=False, encoding="utf-8-sig")
    summaries = []
    for rate, group in paired.groupby("rate_m_d"):
        group = group.sort_values("day")
        first, last, transient = group.iloc[0], group.iloc[-1], group[group.day > 0]
        summaries.append(dict(rate_m_d=float(rate), final_day=int(last.day), final_reservoir_level_m=float(last.reservoir_level_m),
                              initial_GeoStudio_FoS=float(first.GeoStudio), initial_HIC_iPINN_FoS=float(first.HIC_iPINN),
                              final_GeoStudio_FoS=float(last.GeoStudio), final_HIC_iPINN_FoS=float(last.HIC_iPINN),
                              transient_FoS_MAE=float(transient.absolute_difference.mean()),
                              transient_mean_relative_difference_percent=float(transient.relative_difference_percent.mean()),
                              transient_snapshots=len(transient)))
    pd.DataFrame(summaries).to_csv(OUT / "factor_of_safety_summary.csv", index=False, encoding="utf-8-sig")
    save("factor_of_safety_summary.json", summaries)
    verify_hashes(protected)
    for item in read("paired_input_manifest.json"):
        assert sha(item["paired_input"]) == item["sha256"]
    verification = dict(status="PASS", analyses=len(rows), paired_snapshots=len(paired),
                        transient_snapshots=int((paired.day > 0).sum()), solver=str(SOLVER), solver_timings=timings,
                        MAE_against_exact_original_geometry_FoS=float(results.absolute_solver_check_difference.mean()),
                        pressure_transfer_MAE_kPa=float(results.pwp_transfer_MAE_kPa.mean()),
                        all_pressure_transfers_checked=True, all_left_and_right_boundary_resultants_checked=True,
                        all_slice_strengths_checked=True, all_effective_normal_stresses_positive=True,
                        specified_2p3_degree_interface_preserved=True, theta_r=0.08, right_total_head_m=157,
                        protected_original_files=len(protected), original_hashes_unchanged=True,
                        source_reference_fields_recomputed=False, HIC_retrained=False,
                        original_reference_convergence_flags=read("hydraulic_version_verification.json")["original_reference_convergence_flags"],
                        separate_time_step_diagnostic=diagnostic,
                        input_XML_sha256=sha(model_path), protocol_sha256=sha(OUT / "calculation_protocol.json"))
    save("solver_verification.json", verification)
    archive = OUT / "HIC_GeoStudio_rise_interface_farfield.gsz"
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as z:
        z.write(model_path, archive.stem+".xml")
        for case in cases:
            for path in (run / case["name"]).rglob("*"):
                if path.is_file():
                    z.write(path, path.relative_to(run).as_posix())
    progress("complete_verified", summaries=summaries, verification_file=str(OUT / "solver_verification.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["prepare", "solve", "all"], default="all")
    args = parser.parse_args()
    try:
        if args.stage in ("prepare", "all"):
            prepare()
        if args.stage in ("solve", "all"):
            solve()
    except Exception as e:
        progress("failed", error=repr(e))
        raise
