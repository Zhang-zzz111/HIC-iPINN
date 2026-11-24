"""Prepare and solve the 2.7 m/day rising-reservoir one-at-a-time study."""
import argparse
import copy
import hashlib
import json
import os
import re
import shutil
import subprocess
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np


CASES = {
    "vg_uniform": (0.58, 10, 2.0),
    "vg_Ks_minus20": (0.464, 10, 2.0),
    "vg_Ks_plus20": (0.696, 10, 2.0),
    "vg_a_minus20": (0.58, 8, 2.0),
    "vg_a_plus20": (0.58, 12, 2.0),
    "vg_n_minus20": (0.58, 10, 1.6),
    "vg_n_plus20": (0.58, 10, 2.4),
}
DAYS = 11
STEADY = "initial_steady"
RISE = "rise_2p7"
MATERIAL = "Functions/Material/Hydraulic"
SOURCE_HASH = "f909c29c9d88d8c51d09323b8ce7ae85a58ba861672a17bbe1a249808f5ed493"
DEFAULT_SOLVER = Path(r"G:\Software\GEO-SLOPE\GeoStudio 8\Bin\GeoCmd.exe")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def canonical(element):
    return (element.tag, tuple(sorted(element.attrib.items())), (element.text or "").strip(),
            tuple(canonical(child) for child in element))


def save_json(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(path)


def conductivity(suction, ks, a, n):
    # Stable evaluation from the original reviewer 11 analysis.
    y = np.maximum(np.asarray(suction, dtype=float) / a, 1e-300)
    m = 1 - 1 / n
    log_sum = np.logaddexp(0, n * np.log(y))
    effective_saturation = np.exp(-m * log_sum)
    term = -np.expm1((n - 1) * np.log(y) - m * log_sum)
    return ks * np.sqrt(effective_saturation) * term**2


def check_curves(curves, case):
    ks, a, n = CASES[case]
    fn = curves.find("KFns/KFn")
    wc = curves.find("VolWCFns/VolWCFn")
    assert fn.findtext("ID") == wc.findtext("ID") == "1"
    assert fn.find("Estimate") is None
    wc_text = wc.findtext("Function")
    for tag, value in (("A", a), ("N", n), ("ResWC", .08), ("SatWC", .45)):
        assert float(re.search(rf",{tag}=([^,)]+)", wc_text)[1]) == value
    points = fn.findall("Points/Point")
    suction = np.array([float(pt.get("X")) for pt in points])
    values = np.array([float(pt.get("Y")) for pt in points])
    np.testing.assert_allclose(suction, np.geomspace(1e-5, 1e5, 501), rtol=1e-12, atol=0)
    expected = conductivity(suction, ks, a, n)
    # Tiny conductivities are sensitive to floating-point cancellation in the dry tail.
    np.testing.assert_allclose(values, expected, rtol=1e-8, atol=1e-18)


def collect_inputs(destination, source, archive):
    destination.mkdir(parents=True, exist_ok=True)
    if digest(source) != SOURCE_HASH:
        raise ValueError(f"Unexpected rising project: {source}")
    shutil.copyfile(source, destination / "rise.xml")
    files = {}
    for case in CASES:
        project = archive / "solver" / case / "reference.xml"
        curves = ET.parse(project).find(MATERIAL)
        check_curves(curves, case)
        path = destination / (case + ".xml")
        ET.ElementTree(curves).write(path, encoding="utf-8", xml_declaration=True)
        files[case] = {"archived_project": str(project), "archived_project_sha256": digest(project),
                       "hydraulic_functions_sha256": digest(path)}
    save_json(destination / "provenance.json",
              {"rise_project": str(source), "rise_sha256": SOURCE_HASH,
               "drawdown_method": str(archive / "code" / "review11_vg_reference.py"),
               "hydraulic_functions": files})


def rising_template(source):
    assert digest(source) == SOURCE_HASH
    root = ET.parse(source).getroot()
    saved_root = copy.deepcopy(root)
    select = {"1": STEADY, "19": RISE}
    for section, tag in [("Analyses", "ID"), ("Contexts", "AnalysisID"), ("SeepItems", "AnalysisID")]:
        parent = root.find(section)
        for item in list(parent):
            if item.findtext(tag) not in select:
                parent.remove(item)
        parent.set("Len", str(len(parent)))
        assert {item.findtext(tag) for item in parent} == set(select)
    steady, transient = root.findall("Analyses/Analysis")
    assert steady.findtext("Method") == "SteadyState" and steady.findtext("ID") == "1"
    assert transient.findtext("Name") == "上升2.7" and transient.findtext("Method") == "Transient"
    assert transient.findtext("ParentID") == "1" and transient.findtext("InitialCondSource") == "Parent"
    assert int(transient.findtext("TimeIncrements/Duration")) == DAYS
    assert [(int(pt.get("ElapsedTime")), pt.get("Step"), pt.get("Save"))
            for pt in transient.findall("TimeIncrements/TimeSteps/TimeStep")] == [
                (d, "1", "true") for d in range(1, DAYS + 1)]
    bcs = {bc.get("ID"): bc.get("Hydraulic") for bc in root.findall("BCs/BC")}
    assert "Value=145,BType=Head" in bcs["10"] and "Value=157,BType=Head" in bcs["11"]
    assert "Value=0,BType=Total Flux" in bcs["9"] and "HydBoundFnNum=19," in bcs["28"]
    chosen_fn = next(fn for fn in root.findall("Functions/Boundary/Hydraulic/BoundFns/BoundFn")
                     if fn.findtext("ID") == "19")
    assert [(float(p.get("X")), float(p.get("Y"))) for p in chosen_fn.findall("Points/Point")] == [
        (0., 145.), (11., 174.7)]
    for context in root.findall("Contexts/Context"):
        cid = context.findtext("AnalysisID")
        src_context = saved_root.find(f'Contexts/Context[AnalysisID="{cid}"]')
        assert canonical(context) == canonical(src_context)
        assert context.find("RegionUsesMaterials/RegionUsesMaterial").get("UsesID") == "1"
        entries = {bc.get("ID"): bc.get("Entry") for bc in context.findall(
            "GeometryUsesHydraulicBCs/GeometryUsesHydraulicBC")}
        assert entries == {"Lines-1": "9", "Lines-2": "10" if cid == "1" else "28",
                           "Lines-3": "9", "Lines-4": "11"}
    assert root.find("Materials/Material/Hydraulic").attrib == {"KFnNum": "1", "VolWCFnNum": "1"}
    for item in (steady, transient):
        item.find("Name").text = select[item.findtext("ID")]
        item.find("ToSolve").text = "true"
    root.find("View/AnalysisLastViewed").text = RISE
    if root.find("View/ContourTime") is not None:
        root.find("View/ContourTime").set("Analysis", RISE)
    for section in ("Coordinates", "GeometryItems", "MeshItems", "BCs", "Functions/Boundary", "Materials"):
        assert canonical(root.find(section)) == canonical(saved_root.find(section))
    return root


def prepare(case, template, inputs, folder):
    root = copy.deepcopy(template)
    material_parent = root.find("Functions/Material")
    original = material_parent.find("Hydraulic")
    curves = ET.parse(inputs / (case + ".xml")).getroot()
    check_curves(curves, case)
    material_parent.remove(original)
    material_parent.append(curves)
    root.find("FileInfo").set("Title", "Reviewer 11 | rise 2.7 | " + case)
    model = folder / "reference.xml"
    buffer = ET.tostring(root, encoding="utf-8", xml_declaration=True)
    if model.exists() and model.read_bytes() != buffer:
        raise RuntimeError(f"Different project already exists in {folder}")
    if not model.exists():
        model.write_bytes(buffer)
    return model


def solve(model, name, solver):
    folder = model.parent
    marker = folder / (name + "_run.json")
    last = folder / name / ("011" if name == RISE else "001") / "node.csv"
    if marker.is_file() and last.is_file():
        info = json.loads(marker.read_text(encoding="utf-8"))
        if info["project_sha256"] == digest(model) and info["returncode"] == 0:
            return
    print(f"{folder.name} / {name}", flush=True)
    start = time.monotonic()
    command = [str(solver), str(model), name, "/solve", "/log:" + str(folder / (name + ".log"))]
    temp_dir = folder / "temp"
    temp_dir.mkdir(exist_ok=True)
    env = dict(os.environ, TEMP=str(temp_dir), TMP=str(temp_dir))
    with (folder / (name + "_console.log")).open("wb") as console:
        result = subprocess.run(command, cwd=folder, stdout=console, stderr=subprocess.STDOUT,
                                env=env,
                                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    elapsed = time.monotonic() - start
    save_json(marker, {"analysis": name, "solver": str(solver), "project_sha256": digest(model),
                       "returncode": result.returncode, "seconds": elapsed})
    if result.returncode != 0 or not last.is_file():
        raise RuntimeError(f"{folder.name}/{name}: GeoCmd {result.returncode}, output {last.exists()}")
    print(f"  finished in {elapsed:.1f} s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).parent)
    parser.add_argument("--source", type=Path, help="original rising XML for first-time input collection")
    parser.add_argument("--archive", type=Path, help="reviewer 11 drawdown project for input collection")
    parser.add_argument("--solver", type=Path, default=DEFAULT_SOLVER)
    parser.add_argument("--case", choices=["all", *CASES], default="all")
    args = parser.parse_args()
    # Keep the explicit Windows host path so GeoCmd sees the same working directory.
    run_root = args.root.absolute()
    inputs = run_root / "inputs"
    if args.source and args.archive:
        collect_inputs(inputs, args.source, args.archive)
    template = rising_template(inputs / "rise.xml")
    for case in (CASES if args.case == "all" else [args.case]):
        folder = run_root / "solver" / case
        folder.mkdir(parents=True, exist_ok=True)
        model = prepare(case, template, inputs, folder)
        solve(model, STEADY, args.solver)
        solve(model, RISE, args.solver)
