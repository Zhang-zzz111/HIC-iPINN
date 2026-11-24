"""Independent GeoStudio reference generation for reviewer 11; no training here."""
from pathlib import Path
from datetime import datetime
import argparse, copy, csv, hashlib, json, math, os, re, subprocess, time
import xml.etree.ElementTree as ET
import numpy as np

ROOT = Path(r"G:\UBZ\Journal of Hydrology\审稿意见11_非均质与水力参数敏感性_20261114")
SOURCE = Path(r"G:\Software\Pycharm\Project1\提交版程序\预测结果时间\GeoStudio批量结果_30m_40工况\下降\fall.xml")
HIC = Path(r"G:\UBZ\Journal of Hydrology\HIC-iPINN_完整互补残差_20261111\sources\corrected\hic.py")
SOLVER = Path(r"G:\Software\GEO-SLOPE\GeoStudio 8\Bin\GeoCmd.exe")
EXPECTED_SOURCE = "8d6fb7087dee2aa92dd8cdcf88a381e24d9b96c76687d98ac8bc24830cf41578"
EXPECTED_HIC = "c72d2f1bc0852e2122775ed4de64200f1a6193ad59aae86a94e5557d5db1900e"


def now(): return datetime.now().astimezone().isoformat(timespec="seconds")


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        while b := f.read(1024 * 1024): h.update(b)
    return h.hexdigest()


def save(path, data):
    path=Path(path);path.parent.mkdir(parents=True, exist_ok=True)
    temporary=path.with_name(path.name+f'.{os.getpid()}.tmp')
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(temporary,path)


def canonical(node):
    return (node.tag, tuple(sorted(node.attrib.items())), (node.text or "").strip(), tuple(canonical(c) for c in node))


def inputs():
    assert sha(SOURCE) == EXPECTED_SOURCE
    assert sha(HIC) == EXPECTED_HIC
    tree = ET.parse(SOURCE)
    root = tree.getroot()
    wc = root.findtext("Functions/Material/Hydraulic/VolWCFns/VolWCFn/Function")
    assert "ResWC=0.08" in wc and "SatWC=0.45" in wc
    elements = root.findall("MeshItems/Elements/EL")
    used = {int(n) for e in elements for n in e.get("Node").split(",")}
    nodes = sorted((int(n.get("ID")), float(n.get("X")), float(n.get("Y")))
                   for n in root.findall("MeshItems/Nodes/N") if int(n.get("ID")) in used)
    assert len(elements) == 6400 and len(nodes) == 6601
    return tree, root, np.array(nodes)


def prepare(group, ks_scale=1., rates=(2.7,)):
    tree, root, nodes = inputs()
    original = copy.deepcopy(root)
    run = ROOT / "solver" / group
    run.mkdir(parents=True, exist_ok=True)
    model = run / "reference.xml"
    if model.exists():
        audit = json.loads((run / "input_audit.json").read_text(encoding="utf-8"))
        assert sha(model) == audit["project_sha256"]
        return model, audit
    select = {"1": "initial_steady"}
    rate_ids = {}
    for a in root.findall("Analyses/Analysis"):
        match = re.search(r"下降([0-9.]+)m", a.findtext("Name", ""))
        if match and any(abs(float(match[1])-r)<1e-8 for r in rates):
            rate = float(match[1]); aid = a.findtext("ID")
            select[aid] = "drawdown_" + str(rate).replace(".", "p")
            rate_ids[aid] = rate
    assert len(rate_ids) == len(rates)
    for section, idtag in [("Analyses", "ID"), ("Contexts", "AnalysisID"), ("SeepItems", "AnalysisID")]:
        parent = root.find(section)
        for child in list(parent):
            if child.findtext(idtag) not in select: parent.remove(child)
        parent.set("Len", str(len(parent)))
    for a in root.findall("Analyses/Analysis"):
        aid = a.findtext("ID"); a.find("Name").text = select[aid]
        a.find("ToSolve").text = "true"
        if aid != "1":
            assert a.findtext("ParentID") == "1" and a.findtext("InitialCondSource") == "Parent"
            cap = math.floor(30/rate_ids[aid]+1e-9)
            assert int(a.findtext("TimeIncrements/Duration")) == cap
            assert len(a.findall("TimeIncrements/TimeSteps/TimeStep")) == cap
    # Scale the active tabulated conductivity, preserving its original shape.
    if ks_scale != 1:
        for pt in root.findall("Functions/Material/Hydraulic/KFns/KFn/Points/Point"):
            if pt.get("Y"):
                pt.set("Y", format(float(pt.get("Y"))*ks_scale, ".17g"))
        for hyd in root.findall("Materials/Material/Hydraulic"):
            if hyd.get("KSat"): hyd.set("KSat", format(float(hyd.get("KSat"))*ks_scale, ".17g"))
        est = root.find("Functions/Material/Hydraulic/KFns/KFn/Estimate")
        est.text = re.sub(r"HydKSat=[0-9.eE+-]+", "HydKSat="+format(.58*ks_scale,".17g"), est.text)
    for path in ["Coordinates", "GeometryItems", "MeshItems", "BCs", "Functions/Boundary"]:
        assert canonical(root.find(path)) == canonical(original.find(path)), path
    root.find("FileInfo").set("Title", "Reviewer11 independent reference: "+group)
    root.find("View/AnalysisLastViewed").text = select[next(iter(rate_ids))]
    for path in ["View/ContourTime"]:
        node = root.find(path)
        if node is not None: node.set("Analysis", select[next(iter(rate_ids))])
    ET.indent(tree, space="  ")
    tree.write(model, encoding="utf-8", xml_declaration=True)
    audit = {"created_at": now(), "group": group, "source": str(SOURCE), "source_sha256": EXPECTED_SOURCE,
             "project_sha256": sha(model), "nodes": 6601, "elements": 6400, "theta_r": .08,
             "theta_s": .45, "a_kpa": 10., "n": 2., "m": .5, "Ks_m_day": .58*ks_scale,
             "analyses": [{"id": key, "name": val, "rate_m_d": rate_ids.get(key),
                           "days": math.floor(30/rate_ids[key]+1e-9) if key in rate_ids else 0} for key,val in select.items()],
             "mesh_exactly_preserved": True, "geometry_exactly_preserved": True,
             "boundary_definitions_exactly_preserved": True, "initial_source": "own steady-state parent with original steady boundary settings",
             "conductivity_definition": "original tabulated K(suction), scaled only in magnitude", "training_started": False}
    save(run / "input_audit.json", audit)
    return model, audit


def read_nodes(path, grid):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        records = {int(r["Node"]): r for r in csv.DictReader(f)}
    assert set(records) == set(grid[:,0].astype(int))
    total = np.array([float(records[int(i)]["TotalHead"]) for i in grid[:,0]])
    assert np.isfinite(total).all()
    return total-grid[:,2], total


def run_and_audit(group, ks_scale=1., rates=(2.7,)):
    model, audit = prepare(group, ks_scale, rates)
    run = model.parent
    finished = run / "reference_audit.json"
    if finished.exists():
        print(f"Already completed: {group}", flush=True); return
    _,_,grid = inputs()
    timings=[]
    for a in audit["analyses"]:
        name=a["name"]
        last_day=1 if a['rate_m_d'] is None else a['days']
        final_file = run/name/f"{last_day:03d}"/"node.csv"
        if final_file.exists():
            timings.append({"analysis": name, "reused_completed_solver_output": True})
            continue
        print(f"{now()} Solving {group}/{name}", flush=True)
        started=time.monotonic()
        with (run / f"{name}_console.log").open("wb") as stream:
            p = subprocess.Popen([str(SOLVER), str(model), name, "/solve", "/log:"+str(run/f"{name}.log")],
                                 stdout=stream, stderr=subprocess.STDOUT, cwd=run, creationflags=0x08000000)
            save(ROOT / "reference_status.json", {"updated_at":now(),"phase":"GeoStudio reference only", "group":group,
                                                  "analysis":name,"solver_pid":p.pid,"training_started":False})
            code=p.wait()
        assert code==0,(group,name,code)
        timings.append({"analysis":name,"seconds":time.monotonic()-started})
    generated=[]
    for a in audit["analyses"]:
        folder=run/a["name"]
        if a["rate_m_d"] is None:continue
        heads=[]
        for day in range(a["days"]+1):
            folderday=folder/f"{day:03d}"
            pressure,total=read_nodes(folderday/"node.csv",grid)
            heads.append(pressure)
            if day:
                with (folderday/"iteration.csv").open(encoding="utf-8-sig",newline="") as f: iters=list(csv.DictReader(f))
                assert int(iters[-1]["PressureHeadUnconvNodes"])==0,(group,day,iters[-1])
                # Fixed right head and submerged left head, including bottom corners.
                assert abs(total[grid[:,1]==400][0]-195)<1e-6
                assert abs(total[0]-(175-a["rate_m_d"]*day))<1e-6
        field=np.array(heads)
        dest=ROOT/"references"/group/(a["name"]+".npz");dest.parent.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(dest,node_id=grid[:,0].astype(int),x=grid[:,1],z=grid[:,2],
                            day=np.arange(a["days"]+1),rate_m_d=a["rate_m_d"],psi=field)
        entry={"rate_m_d":a["rate_m_d"],"days":a["days"],"reference":str(dest),"reference_sha256":sha(dest),
               "all_saved_steps_converged":True,"submerged_left_and_right_head_checks_pass":True}
        if group=="baseline_control":
            matches=[p for p in SOURCE.parent.glob(f"库水位下降{a['rate_m_d']:g}m*") if (p/"000/node.csv").exists()]
            assert len(matches)==1, matches
            oldfolder=matches[0]
            original=[]
            for day in range(a["days"]+1):original.append(read_nodes(oldfolder/f"{day:03d}"/"node.csv",grid)[0])
            diff=field-np.asarray(original)
            entry.update(original_reference_MAE_m=float(abs(diff).mean()),original_reference_max_abs_m=float(abs(diff).max()))
            assert np.allclose(diff,0,rtol=0,atol=1e-7),entry
        generated.append(entry)
    assert sha(SOURCE)==EXPECTED_SOURCE and sha(HIC)==EXPECTED_HIC
    save(finished,{"finished_at":now(),"group":group,"status":"PASS","source_unchanged":True,
                   "nodes":6601,"elements":6400,"theta_r":.08,"references":generated,"timings":timings})
    print(json.dumps({"group":group,"status":"PASS","references":generated},ensure_ascii=False),flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("group",choices=["baseline_control","Ks_minus20","Ks_plus20"]);args=ap.parse_args()
    ROOT.mkdir(parents=True,exist_ok=True)
    run_and_audit(args.group, {"baseline_control":1.,"Ks_minus20":.8,"Ks_plus20":1.2}[args.group])
