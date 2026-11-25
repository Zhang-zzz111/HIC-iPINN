"""Evaluate Table 2 and Figure 10 drawdown diagnostics at their published times."""
import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
import torch

from predict import ROOT, COMPONENTS, drawdown_cases, load_model, source
from PINN import water_budget

PHYSICAL = ROOT / "PINN/HIC-iPINN/drawdown/results/table2_physics"
POINTS = ROOT / "PINN/HIC-iPINN/drawdown/physical_checks/evaluation_points.npz"
MODELS = ("HIC-iPINN",) + COMPONENTS


def records(name):
    if name == "HIC-iPINN":
        return PHYSICAL / "boundary_only"
    return ROOT / "PINN/Components" / name / "drawdown/physical_checks"


def tensor(module, values, grad=False):
    return torch.as_tensor(np.asarray(values), device=module.device, dtype=torch.float32).reshape(-1, 1).requires_grad_(grad)


def field(m, model, x, z, t, v, kind="pressure"):
    outputs = []
    needs_grad = kind != "pressure"
    for first in range(0, len(x), 8192 if not needs_grad else 2048):
        last = first + (8192 if not needs_grad else 2048)
        xx, zz = tensor(m, x[first:last], needs_grad), tensor(m, z[first:last], needs_grad)
        tt = torch.full_like(xx, float(t)).requires_grad_(needs_grad)
        vv = torch.full_like(xx, float(v))
        with torch.set_grad_enabled(needs_grad):
            if kind == "pde":
                result = m.pde_residual(model, xx, zz, tt, vv)
            else:
                psi = model(xx, zz, tt, vv)
                if kind == "boundary":
                    px = torch.autograd.grad(psi.sum(), xx)[0]
                    result = torch.cat((psi, m.K_from_table(psi) * px), dim=1)
                else:
                    result = psi
        outputs.append(result.detach().cpu().double().numpy())
    values = np.concatenate(outputs)
    if not np.isfinite(values).all():
        raise FloatingPointError(f"Nonfinite {kind} at v={v},t={t}")
    return values


def flux(module, model, x, z, day, rate):
    data = water_budget.field(module, model, x, z, day, rate, gradients=True)
    return data[:, 0], data[:, 2], data[:, 3]


def endpoint(m, model, rate, day, samples):
    result = {'rate':rate, 'day':day}
    profiles = {}
    for region in ('global','front'):
        r = field(m,model,samples[region+'_x'],samples[region+'_z'],day,-rate,'pde').ravel()
        result['PDE_'+region] = float(np.mean(abs(r)))
        result['PDE_'+region+'_signed'] = float(np.mean(r))
        assert abs(result['PDE_'+region+'_signed']) <= result['PDE_'+region]+1e-12
        profiles['PDE_'+region] = r
    H = float(m.Hres_of_t_v(tensor(m,[day]),tensor(m,[-rate])).item())
    result['reservoir_head_m'] = H
    zsub = float(m.Z0_BED)+(H-float(m.Z0_BED))*samples['left_sub_u']
    zexp = max(H+1e-4,float(m.Z0_BED)+1e-4)+(float(m.Z_TOP)-max(H+1e-4,float(m.Z0_BED)+1e-4))*samples['left_exp_u']
    sub = field(m,model,np.zeros(len(zsub)),zsub,day,-rate).ravel()
    exp = field(m,model,np.zeros(len(zexp)),zexp,day,-rate,'boundary')
    result['Left_sub'] = float(np.mean(abs(sub-(H-zsub))))
    result['Left_exp'] = float(np.mean(np.maximum(exp[:,0],0.)))
    result['Left_flux'] = float(np.mean(np.maximum(-exp[:,1],0.)))
    result['Complementarity_RMS'] = float(np.sqrt(np.mean(((exp[:,0]/30.)*(exp[:,1]/.58))**2)))
    profiles.update(left_sub_z=zsub,left_sub_psi=sub,left_exp_z=zexp,left_exp_psi=exp[:,0],left_exp_qn=exp[:,1])
    xx = np.linspace(0.,float(m.DOMAIN_L),401)
    bed = float(m.Z0_BED)+float(m.tan_theta)*xx
    psi, qx, qz = flux(m,model,xx,bed,day,-rate)
    qn = (float(m.tan_theta)*qx-qz)/math.sqrt(1.+float(m.tan_theta)**2)
    result['Bottom_flux'] = float(np.mean(abs(qn)))
    profiles.update(bed_x=xx,bed_qn=qn)
    trap = np.trapezoid if hasattr(np, 'trapezoid') else np.trapz
    tops=[]
    for n in (401,801):
        x=np.linspace(0.,float(m.DOMAIN_L),n)
        _,_,qz=flux(m,model,x,np.full_like(x,float(m.Z_TOP)),day,-rate)
        tops.append(float(trap(abs(qz),x)/float(m.DOMAIN_L)))
    result['Top_flux']=tops[-1]
    result['top_401_801_absolute_difference']=abs(tops[-1]-tops[0])
    result['top_401_801_relative_difference']=abs(tops[-1]-tops[0])/max(tops[-1],1e-30)
    assert result['top_401_801_relative_difference']<.005
    negative = exp[:, 0] < 0
    result['Left_flux_negative'] = float(np.abs(exp[negative, 1]).mean()) if negative.any() else None
    return result, profiles


def evaluate(name, case, points, recompute_budget=False):
    rate, day = case["rate_m_d"], case["day"]
    extended = rate * day > 30 + 1e-10
    model, module = load_model(name, "drawdown", extended, rate * day)
    if name in COMPONENTS:
        module = source(ROOT / "PINN/Components" / name / "drawdown/model.py", "extended" if extended else "")
    row, _ = endpoint(module, model, rate, day, points)
    history_file = records(name) / f"mass_{rate}/time_history.json"
    history = json.loads(history_file.read_text(encoding="utf-8"))
    if history[-1]["t_days"] != day:
        raise ValueError(f"{history_file} ends on day {history[-1]['t_days']}, expected {day}.")
    if recompute_budget:
        for sample in history:
            t = sample.get("field_evaluated_at_day", sample["t_days"])
            values = water_budget.spatial_budget(module, model, t, -rate, sample["spatial_order"], sample["root_probes"])
            sample.update({k: v for k, v in values.items() if k != "t_days"})
    row["Mass_balance"] = water_budget.cumulative(history)["Mass_balance_dimensionless"]
    reference = case["GeoStudio_right_outflow_m2_d"]
    row["Right_relative_percent"] = 100 * abs(history[-1]["Q_right_m2_d"] - reference) / abs(reference)
    return dict(model=name, **row)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS)
    parser.add_argument("--rate", type=float, choices=[c["rate_m_d"] for c in drawdown_cases()])
    parser.add_argument("--recompute-budget", action="store_true",
                        help="Re-evaluate spatial quadrature at every stored integration time before integrating.")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/drawdown_physics.csv")
    args = parser.parse_args()
    torch.set_num_threads(4)
    rows = []
    with np.load(POINTS) as points:
        for name in ([args.model] if args.model else MODELS):
            for case in drawdown_cases():
                if args.rate is None or args.rate == case["rate_m_d"]:
                    rows.append(evaluate(name, case, points, args.recompute_budget))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    if args.model is None:
        by_case = {(row["model"], row["rate"]): row for row in rows}
        with args.output.with_name(args.output.stem + "_pde_ratios.csv").open("w", newline="") as stream:
            ratios = csv.writer(stream)
            ratios.writerow(["rate_m_d", "day", "PDE_global_ratio", "PDE_front_ratio"])
            for row in rows:
                if row["model"] == "Without-PDE":
                    baseline = by_case["HIC-iPINN", row["rate"]]
                    ratios.writerow([row["rate"], row["day"], row["PDE_global"] / baseline["PDE_global"],
                                     row["PDE_front"] / baseline["PDE_front"]])
    print(f"{args.output} ({len(rows)} model–scenario combinations)")


if __name__ == "__main__":
    main()
