from pathlib import Path
import argparse
import copy
import csv
import os
import re
import subprocess
import traceback
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from experiment import ROOT, NATIVE, SOLVER, JOURNAL, DIRECTIONS, RATES, RATIO, BASE_KS, NEW_KS, case_name, now, save_json, sha

def canonical(el):
    return el.tag, sorted(el.attrib.items()), (el.text or "").strip(), [canonical(e) for e in el]

def project_path(direction):
    return ROOT / "geostudio" / direction / (direction + "_Ks0696.xml")

def make_project(direction):
    spec = DIRECTIONS[direction]
    bundled = ROOT / "provenance" / direction / "original_project.xml"
    origin = bundled if bundled.is_file() else NATIVE / spec["cn"] / spec["xml"]
    assert sha(origin) == spec["xml_sha"]
    tree = ET.parse(origin)
    root = tree.getroot()
    prior = copy.deepcopy(root)
    keep = {"1": "steady"}
    for a in root.findall("Analyses/Analysis"):
        m = re.search(spec["cn"] + r"\s*([0-9.]+)", a.findtext("Name", ""))
        if m:
            v = int(round(10 * float(m[1])))
            if v in RATES:
                assert case_name(v) not in keep.values()
                keep[a.findtext("ID")] = case_name(v)
                assert a.findtext("ParentID") == "1" and a.findtext("InitialCondSource") == "Parent"
                assert int(a.findtext("TimeIncrements/Duration")) == 300 // v
                assert len(a.findall("TimeIncrements/TimeSteps/TimeStep")) == 300 // v
    assert len(keep) == len(RATES) + 1
    for aid, label in keep.items():
        if label == "steady":
            continue
        ctx = root.find(f"Contexts/Context[AnalysisID='{aid}']")
        mapping = {n.get("ID"):n.get("Entry") for n in ctx.findall("GeometryUsesHydraulicBCs/GeometryUsesHydraulicBC")}
        left = root.find(f"BCs/BC[@ID='{mapping['Lines-2']}']").get("Hydraulic")
        right = root.find(f"BCs/BC[@ID='{mapping['Lines-4']}']").get("Hydraulic")
        assert ("Review=true" if direction == "drawdown" else "Review=false") in left
        assert f"Value={spec['right']:g}," in right
    for section, key in (("Analyses", "ID"), ("Contexts", "AnalysisID"), ("SeepItems", "AnalysisID")):
        parent = root.find(section)
        for child in list(parent):
            if child.findtext(key) not in keep:
                parent.remove(child)
        parent.set("Len", str(len(parent)))
    for a in root.findall("Analyses/Analysis"):
        a.find("Name").text = keep[a.findtext("ID")]
        a.find("ToSolve").text = "true"
    fn = root.find("Functions/Material/Hydraulic/KFns/KFn")
    pts = [p for p in fn.findall("Points/Point") if p.get("Y")]
    original_k = np.array([float(p.get("Y")) for p in pts])
    assert len(pts) == 20 and original_k[0] == BASE_KS
    for p, val in zip(pts, original_k):
        p.set("Y", format(val * RATIO, ".17g"))
    for mat in root.findall("Materials/Material/Hydraulic"):
        if mat.get("KSat"):
            assert float(mat.get("KSat")) == BASE_KS
            mat.set("KSat", str(NEW_KS))
    est = fn.find("Estimate")
    est.text, changed = re.subn(r"HydKSat=[0-9.eE+-]+", f"HydKSat={NEW_KS}", est.text)
    assert changed == 1
    assert np.allclose([float(p.get("Y")) for p in pts], original_k * RATIO, atol=0, rtol=1e-14)
    fields = ("MeshItems", "Coordinates", "GeometryItems", "BCs", "Functions/Boundary",
              "Functions/Material/Hydraulic/VolWCFns")
    for key in fields:
        assert canonical(root.find(key)) == canonical(prior.find(key)), key
    wc = root.findtext("Functions/Material/Hydraulic/VolWCFns/VolWCFn/Function")
    assert all(s in wc for s in ("SatWC=0.45", "ResWC=0.08", "A=10", "N=2", "Mv=0"))
    root.find("FileInfo").set("Title", "Ks 0.696 m per day " + direction)
    root.find("View/AnalysisLastViewed").text = "steady"
    contour_time = root.find("View/ContourTime")
    if contour_time is not None:
        contour_time.set("Analysis", "steady")
    dest = project_path(direction)
    dest.parent.mkdir(parents=True, exist_ok=True)
    content = ET.tostring(root, encoding="utf-8", xml_declaration=True)
    if dest.exists():
        assert dest.read_bytes() == content, dest
    else:
        dest.write_bytes(content)
    save_json(dest.parent / "template.json", {
        "source": str(origin), "source_sha256": sha(origin), "project_sha256": sha(dest),
        "Ks_m_per_day": NEW_KS, "conductivity_ratio": RATIO, "retention": wc,
        "conductivity_points_rescaled": len(pts), "verified_original_sections": list(fields),
        "analysis_ids": keep,
    })

def nodes(root):
    elements = root.findall("MeshItems/Elements/EL")
    ids = {int(i) for e in elements for i in e.get("Node").split(",")}
    grid = sorted((int(n.get("ID")), float(n.get("X")), float(n.get("Y")))
                  for n in root.findall("MeshItems/Nodes/N") if int(n.get("ID")) in ids)
    assert len(elements) == 6400 and len(grid) == 6601
    return np.array(grid, dtype=float)

def heads(path, grid):
    with path.open(encoding="utf-8-sig", newline="") as f:
        records = {int(r["Node"]): float(r["TotalHead"]) for r in csv.DictReader(f)}
    ids = grid[:, 0].astype(int)
    assert set(records) == set(ids)
    h = np.array([records[i] for i in ids])
    assert np.isfinite(h).all()
    return h

def solve(direction):
    model = project_path(direction)
    area = model.parent
    root = ET.parse(model).getroot()
    grid = nodes(root)
    spec = DIRECTIONS[direction]
    outputs = ROOT / "references" / direction
    solver_temp = area / "solver_temp"
    solver_temp.mkdir(exist_ok=True)
    env = dict(os.environ, TEMP=str(solver_temp), TMP=str(solver_temp))
    outputs.mkdir(parents=True, exist_ok=True)
    # The two steady solutions must exist before any transient child is started.
    order = [None, 27, 10, 15, 20, 25, 30] + [v for v in RATES if v not in (27, 10, 15, 20, 25, 30)]
    completed = []
    for v in order:
        name = case_name(v) if v is not None else "steady"
        folder = area / name
        days = range(1, 2) if v is None else range(300 // v + 1)
        marker = area / "checked" / (name + ".json")
        pack = outputs / (name + ".npz")
        if marker.is_file() and pack.is_file():
            import json
            prev = json.loads(marker.read_text(encoding="utf-8"))
            assert prev["project_sha256"] == sha(model) and prev["reference_sha256"] == sha(pack)
            completed.append(name)
            continue
        print(now(), direction, name, "solving", flush=True)
        with (area / (name + "_console.log")).open("wb") as log:
            subprocess.run([str(SOLVER), str(model), name, "/solve", "/log:" + str(area / (name + ".log"))],
                           cwd=area, env=env, stdout=log, stderr=subprocess.STDOUT, check=True,
                           creationflags=subprocess.CREATE_NO_WINDOW)
        data = []
        unconv = {}
        for day in days:
            head = heads(folder / f"{day:03}" / "node.csv", grid)
            data.append(head - grid[:, 2])
            if v is not None:
                left = spec["left"] + spec["sign"] * v * day / 10
                assert abs(head[grid[:,1] == 0][0] - left) < 1e-5, (name, day, left, head[0])
                assert abs(head[grid[:,1] == 400][0] - spec["right"]) < 1e-5
            if v is None or day > 0:
                with (folder / f"{day:03}" / "iteration.csv").open(encoding="utf-8-sig", newline="") as f:
                    it = list(csv.DictReader(f))
                remaining = int(it[-1]["PressureHeadUnconvNodes"])
                if remaining:
                    unconv[str(day)] = remaining
        data = np.array(data)
        if v is not None:
            with np.load(outputs / "steady.npz") as steady:
                assert np.allclose(data[0], steady["psi"][0], rtol=0, atol=3e-5)
        item = {"name": name, "days": [0] if v is None else list(days), "nodes": len(grid),
                "converged": not unconv, "reported_unconverged_nodes_by_day": unconv}
        if direction == "drawdown" and v == 27:
            old = JOURNAL / "审稿意见11_非均质与水力参数敏感性_20261114" / "references" / "Ks_plus20" / "drawdown_2p7.npz"
            bundled = ROOT / "provenance" / "drawdown" / "previous_Ks_plus20_2p7.npz"
            if bundled.is_file():
                old = bundled
            with np.load(old) as control:
                assert np.array_equal(control["node_id"], grid[:,0])
                maxerr = float(np.max(np.abs(control["psi"]-data)))
                assert maxerr < 3e-5, maxerr
                item["archived_2p7_max_abs_difference_m"] = maxerr
        np.savez_compressed(pack, day=np.array(item["days"]), node_id=grid[:,0].astype(int), x=grid[:,1],
                            z=grid[:,2], psi=data, rate_m_d=(0 if v is None else spec["sign"]*v/10))
        item.update(reference_sha256=sha(pack), project_sha256=sha(model))
        save_json(marker, item)
        completed.append(name)
        save_json(area/"progress.json", {"completed": completed, "planned": len(order), "updated": now()})
    print(now(), direction, "all references completed", flush=True)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=DIRECTIONS)
    options = ap.parse_args()
    try:
        for direction in DIRECTIONS:
            make_project(direction)
        if options.only:
            solve(options.only)
        else:
            with ThreadPoolExecutor(max_workers=2) as pool:
                list(pool.map(solve, DIRECTIONS))
        print("GeoStudio reference checks passed.", flush=True)
    except Exception:
        traceback.print_exc()
        raise
