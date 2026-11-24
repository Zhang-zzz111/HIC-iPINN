"""Extend only the published Ks=0.696 reference histories for the Day 7 snapshot."""
import csv
import os
from pathlib import Path
import re
import subprocess
import sys
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor

import numpy as np

OUT = Path(__file__).resolve().parent
KS = OUT.parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(KS))
from experiment import DIRECTIONS, SOLVER, save_json, sha
from geostudio import heads, nodes, project_path


def extend(direction):
    destination = OUT / "reference" / direction
    destination.mkdir(parents=True, exist_ok=True)
    source = project_path(direction)
    root = ET.parse(source).getroot()
    spec = DIRECTIONS[direction]
    fixed = {key: ET.tostring(root.find(key)) for key in (
        "Coordinates", "GeometryItems", "MeshItems", "Materials", "Functions/Material", "BCs")}
    grid = nodes(root)
    retention = root.findtext("Functions/Material/Hydraulic/VolWCFns/VolWCFn/Function")
    conductivity = root.find("Functions/Material/Hydraulic/KFns/KFn/Points/Point")
    assert "ResWC=0.08" in retention and abs(float(conductivity.get("Y")) - 0.696) < 1e-12
    child = root.find("Analyses/Analysis[Name='v4p5']")
    steady = root.find("Analyses/Analysis[Name='steady']")
    parent_id, child_id = steady.findtext("ID"), child.findtext("ID")
    assert child.findtext("ParentID") == parent_id
    for group, field in (("Analyses", "ID"), ("Contexts", "AnalysisID"), ("SeepItems", "AnalysisID")):
        container = root.find(group)
        for entry in list(container):
            if entry.findtext(field) not in (parent_id, child_id):
                container.remove(entry)
        container.set("Len", str(len(container)))
    context = root.find(f"Contexts/Context[AnalysisID='{child_id}']")
    boundaries = {b.get("ID"): b.get("Entry") for b in context.findall("GeometryUsesHydraulicBCs/GeometryUsesHydraulicBC")}
    left = root.find(f"BCs/BC[@ID='{boundaries['Lines-2']}']").get("Hydraulic")
    right = root.find(f"BCs/BC[@ID='{boundaries['Lines-4']}']").get("Hydraulic")
    assert f"Value={int(spec['right'])}," in right
    fid = re.search(r"HydBoundFnNum=(\d+)", left)[1]
    curve = root.find(f"Functions/Boundary/Hydraulic/BoundFns/BoundFn[ID='{fid}']/Points")
    points = [(float(p.get("X")), float(p.get("Y"))) for p in curve.findall("Point")]
    def reservoir_level(day):
        return spec["left"] + spec["sign"] * 4.5 * day
    assert points[0] == (0, spec["left"])
    assert all(abs(h - reservoir_level(t)) < 1e-6 for t, h in points)
    for p in list(curve):
        curve.remove(p)
    curve.set("Len", "2")
    for day in (0, 7):
        ET.SubElement(curve, "Point", X=str(day), Y=f"{reservoir_level(day):g}")
    times = child.find("TimeIncrements")
    times.find("Duration").text = times.find("IncrementCount").text = "7"
    steps = times.find("TimeSteps")
    for step in list(steps):
        steps.remove(step)
    steps.set("Len", "7")
    for day in range(1, 8):
        ET.SubElement(steps, "TimeStep", Step="1", ElapsedTime=str(day), Save="true")
    for key, value in fixed.items():
        assert ET.tostring(root.find(key)) == value
    project = destination / f"{direction}_Ks0696_day7.xml"
    payload = ET.tostring(root, encoding="utf-8", xml_declaration=True)
    if project.exists():
        assert payload == project.read_bytes()
    else:
        project.write_bytes(payload)
    temp = destination / "solver_temp"
    temp.mkdir(exist_ok=True)
    for analysis in ("steady", "v4p5"):
        with (destination / f"{analysis}_console.log").open("wb") as console:
            subprocess.run([str(SOLVER), str(project), analysis, "/solve", "/log:" + str(destination / f"{analysis}.log")],
                           cwd=destination, env=dict(os.environ, TEMP=str(temp), TMP=str(temp)),
                           stdout=console, stderr=subprocess.STDOUT, check=True, creationflags=subprocess.CREATE_NO_WINDOW)
    fields = []
    convergence = []
    for day in range(8):
        day_dir = destination / "v4p5" / f"{day:03}"
        head = heads(day_dir / "node.csv", grid)
        assert abs(head[grid[:, 1] == 0][0] - reservoir_level(day)) < 1e-5
        assert abs(head[grid[:, 1] == 400][0] - spec["right"]) < 1e-5
        fields.append(head - grid[:, 2])
        if day:
            with (day_dir / "iteration.csv").open(encoding="utf-8-sig", newline="") as f:
                unconverged = int(list(csv.DictReader(f))[-1]["PressureHeadUnconvNodes"])
            convergence.append(unconverged)
    assert not any(convergence), convergence
    fields = np.asarray(fields)
    with np.load(KS / "references" / direction / "v4p5.npz") as original:
        assert np.array_equal(original["node_id"], grid[:, 0]) and np.array_equal(original["day"], np.arange(7))
        overlap_difference = float(np.abs(fields[:7] - original["psi"]).max())
        assert overlap_difference < 3e-5, overlap_difference
    target = destination / "day7.npz"
    np.savez_compressed(target, node_id=grid[:, 0].astype(int), x=grid[:, 1], z=grid[:, 2], psi=fields[-1],
                        day=7, rate_m_d=4.5 * spec["sign"])
    report = dict(source=str(source), source_sha256=sha(source), project_sha256=sha(project), reference_sha256=sha(target),
                  nodes=len(grid), elements=6400, Ks=0.696, residual_water_content=0.08, left_head_day7=reservoir_level(7),
                  right_head=spec["right"], max_day0_to_6_difference_m=overlap_difference, unconverged_nodes=convergence)
    save_json(destination / "audit.json", report)
    print(direction, report, flush=True)


if __name__ == "__main__":
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(extend, DIRECTIONS))
