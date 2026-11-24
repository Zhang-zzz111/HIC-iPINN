"""Independent time-step diagnostic; never replaces the archived references."""
from pathlib import Path
import json
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
sys.stdout.reconfigure(encoding="utf-8")
import run_rise_stability as task

OUT = task.OUT / "reference_timestep_check_0p8"
assert not OUT.exists()
OUT.mkdir()
root = ET.parse(task.GEO).getroot()
chosen = {}
for analysis in list(root.find("Analyses")):
    name = analysis.findtext("Name")
    if name not in ("稳态", "上升0.8"):
        root.find("Analyses").remove(analysis)
        continue
    ident = analysis.findtext("ID")
    chosen[ident] = analysis
    analysis.find("ToSolve").text = "true"
    analysis.find("Name").text = "IC_Rise_Audit" if name == "稳态" else "Rise_0p8_HalfDay_Audit"
    if name == "上升0.8":
        increments = analysis.find("TimeIncrements")
        increments.find("Duration").text = "37"
        increments.find("IncrementCount").text = "74"
        steps = increments.find("TimeSteps")
        steps.clear()
        steps.set("Len", "74")
        for k in range(1,75):
            ET.SubElement(steps, "TimeStep", Step="0.5", ElapsedTime=str(k*.5), Save="true")
root.find("Analyses").set("Len", "2")
for tag in ["Contexts", "SeepItems"]:
    group = root.find(tag)
    for item in list(group):
        if item.findtext("AnalysisID") not in chosen:
            group.remove(item)
    group.set("Len", str(len(group)))
model = OUT / "rise_0p8_half_day_check.xml"
ET.indent(root, space="  ")
ET.ElementTree(root).write(model, encoding="utf-8", xml_declaration=True)
started = time.monotonic()
with (OUT / "solver.log").open("wb") as output:
    result = subprocess.run([str(task.SOLVER), str(model), "/solve"], cwd=OUT,
                            stdout=output, stderr=subprocess.STDOUT, creationflags=0x08000000)
assert result.returncode == 0
nodes = task.mesh(root)
x, z = nodes.x_m.to_numpy(), nodes.z_m.to_numpy()
times = pd.read_csv(OUT / "Rise_0p8_HalfDay_Audit/time.csv")
rows = []
for day in range(1,38):
    original = pd.read_csv(task.GEO_DIR / f"上升0.8/{day:03d}/node.csv").set_index("Node").loc[nodes.node_id]
    step = int(times.loc[np.isclose(times.Time, day), "Step"].iloc[0])
    diagnostic = pd.read_csv(OUT / f"Rise_0p8_HalfDay_Audit/{step:03d}/node.csv").set_index("Node").loc[nodes.node_id]
    h0, h1 = original.TotalHead.to_numpy()-z, diagnostic.TotalHead.to_numpy()-z
    b = {"x_m":x, "z_m":z, "reservoir_level_m":np.array([145+.8*day])}
    b["Original_pressure_head_m"] = h0[None, :]
    b["Refined_pressure_head_m"] = h1[None, :]
    f0, f1 = task.exact(b, "Original", 0)["FoS_exact_plane"], task.exact(b, "Refined", 0)["FoS_exact_plane"]
    rows.append(dict(day=day, field_head_MAD_m=float(np.mean(abs(h0-h1))),
                     basal_head_MAD_m=float(np.mean(abs(h0[::41]-h1[::41]))),
                     original_FoS_exact=f0, diagnostic_FoS_exact=f1, absolute_FoS_difference=abs(f0-f1),
                     diagnostic_unconverged_nodes=int(times.loc[np.isclose(times.Time, day), "PressureHeadUnconvNodes"].iloc[0])))
pd.DataFrame(rows).to_csv(OUT / "timestep_diagnostic.csv", index=False, encoding="utf-8-sig")
original_day11 = pd.read_csv(task.GEO_DIR / "上升0.8/011/node.csv").set_index("Node").loc[nodes.node_id]
largest = np.argsort(-abs(original_day11.PressureHeadDelta.to_numpy()))[:3]
detail = [dict(node_id=int(nodes.node_id.iloc[i]), x_m=float(x[i]), z_m=float(z[i]),
               elevation_above_interface_m=float(z[i]-(120+16.06566*x[i]/400)),
               last_iteration_head_change_m=float(original_day11.PressureHeadDelta.iloc[i])) for i in largest]
summary = dict(elapsed_seconds=time.monotonic()-started, solver_returncode=result.returncode,
               original_time_step_d=1, diagnostic_time_step_d=.5,
               original_reference_replaced=False, original_flag=dict(rate_m_d=.8, day=11, nodes=3),
               original_three_largest_iteration_updates=detail,
               original_day11_basal_iteration_head_change_MAE_m=float(np.mean(abs(original_day11.PressureHeadDelta.to_numpy()[::41]))),
               diagnostic_unconverged_steps=times[times.PressureHeadUnconvNodes != 0][["Step", "Time", "PressureHeadUnconvNodes"]].to_dict("records"),
               Day11=rows[10], transient_FoS_MAD=float(np.mean([r["absolute_FoS_difference"] for r in rows])),
               purpose="Numerical time-step diagnostic for the original convergence flag; all reported model comparisons continue to use archived original GeoStudio fields.")
(OUT / "diagnostic_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
task.verify_hashes(task.read("protected_original_hashes.json"))
print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
