"""Predict pressure head and the phreatic line for a constant reservoir-level change rate."""
import argparse
import csv
import importlib.util
from pathlib import Path
import sys
from types import FunctionType, MethodType

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
COMPONENTS = ("Soft-IC", "Hard-IC-direct", "Soft-IC-direct", "Without-PDE")
MODELS = ("HIC-iPINN", "MLP", "XGBoost", "XPINN-Spatial", "XPINN-Temporal") + COMPONENTS


def drawdown_cases():
    path = ROOT / "PINN/HIC-iPINN/drawdown/results/table2_physics/cases.csv"
    with path.open(newline="") as stream:
        return [{key: float(value) for key, value in row.items()} for row in csv.DictReader(stream)]


def source(path, profile=""):
    name = "_seepage_" + "_".join(path.relative_to(ROOT).with_suffix("").parts).replace("-", "_")
    if profile:
        name += "_" + profile
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def network(module, path):
    model = module.PINN_SpaceTime(width=128, depth=6, t0=0.0, t1=30.0).to(module.device)
    checkpoint = torch.load(path, map_location=module.device, weights_only=False)
    model.load_state_dict(checkpoint["model_state"])
    return model.eval()


class TreeField(torch.nn.Module):
    def __init__(self, module, model):
        super().__init__()
        self.features = module
        self.trees = model

    def forward(self, x, z, t, rate):
        values = self.features.predict_pressure(self.trees, x.detach().cpu().numpy(),
                                                z.detach().cpu().numpy(), float(t[0, 0]), float(rate[0, 0]))
        return torch.as_tensor(values, device=x.device, dtype=x.dtype).reshape(-1, 1)


def load_model(name, direction, extended, amplitude):
    hic = ROOT / "PINN" / "HIC-iPINN" / direction
    beyond_amplitude = extended and amplitude > 30 + 1e-10
    profile = "extended" if beyond_amplitude else ""
    scanner = source(hic / "model.py", profile)
    if beyond_amplitude:
        ext = source(hic / "amplitude.py")
        scanner.Hres_of_t_v = ext.Hres_of_t_v
    if name == "HIC-iPINN":
        model = network(scanner, hic / "best.pt")
        if beyond_amplitude:
            forward = FunctionType(ext.PINN_SpaceTime.forward.__code__, scanner.__dict__)
            model.forward = MethodType(forward, model)
    elif name in COMPONENTS:
        folder = ROOT / "PINN" / "Components" / name / direction
        if direction == "drawdown":
            component = source(folder / "model.py", profile)
            if beyond_amplitude:
                component.Hres_of_t_v = scanner.Hres_of_t_v
            model = network(component, folder / "best.pt")
            model.extended_time = beyond_amplitude
        else:
            entry = folder / ("amplitude.py" if beyond_amplitude else "model.py")
            model = network(source(entry), folder / "best.pt")
    elif name == "MLP":
        folder = ROOT / "MLP" / direction
        model = network(source(folder / ("amplitude.py" if extended else "model.py")), folder / "best.pt")
    elif name == "XGBoost":
        from xgboost import XGBRegressor
        folder = ROOT / "XGBoost" / direction
        module = source(folder / ("amplitude.py" if beyond_amplitude else "model.py"))
        trees = XGBRegressor()
        trees.load_model(folder / "xgboost_model.json")
        device = "cpu" if extended else scanner.device.type
        trees.set_params(device=device, n_jobs=8)
        model = TreeField(module, trees).eval()
    else:
        folder = ROOT / "PINN" / "XPINN" / direction
        core = source(folder / "baseline_core.py")
        physics = core.load_source(core.make_direction_config(direction))
        split = name.split("-")[1].lower()
        cls = core.SpatialXPINN if split == "spatial" else core.TemporalXPINN
        model = cls(physics, direction).to(physics.device)
        checkpoint = torch.load(folder / split / "best.pt", map_location=physics.device, weights_only=False)
        model.load_state_dict(checkpoint["model_state"])
        model.eval()
    return model, scanner


def coordinates(path):
    if path.suffix.lower() == ".npz":
        with np.load(path) as data:
            return tuple(data[k].copy() for k in ("node_id", "x", "z"))
    data = np.atleast_1d(np.genfromtxt(path, delimiter=",", names=True, encoding="utf-8-sig"))
    return data["node_id"].astype(int), data["x_m"], data["y_m"]


def predict(name, direction, rate, day, mesh, extended=False, line=True):
    model, hydraulic = load_model(name, direction, extended, day * rate)
    ids, x, z = coordinates(mesh)
    v = rate if direction == "rise" else -rate
    fields = []
    with torch.no_grad():
        for start in range(0, len(x), 8192):
            xx = torch.as_tensor(x[start:start+8192], dtype=torch.float32, device=hydraulic.device).reshape(-1, 1)
            zz = torch.as_tensor(z[start:start+8192], dtype=torch.float32, device=hydraulic.device).reshape(-1, 1)
            pred = model(xx, zz, torch.full_like(xx, float(day)), torch.full_like(xx, float(v)))
            fields.append(pred.detach().cpu().numpy().ravel())
        result = dict(node_id=ids, x=x, z=z, predicted_psi=np.concatenate(fields))
        if line:
            xp, zp = hydraulic.predict_phreatic_line(model, t_val=float(day), v_val=float(v),
                       nx=401, nz=801, method="scan", anchor_endpoints=False, left_exit_use_qn=False)
            result.update(predicted_line_x=xp, predicted_line_z=zp)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, default="HIC-iPINN")
    parser.add_argument("--direction", choices=["rise", "drawdown"], required=True)
    parser.add_argument("--rate", type=float, required=True, help="Positive rate magnitude in m/d")
    time = parser.add_mutually_exclusive_group(required=True)
    time.add_argument("--day", type=float, help="Simulation time in days")
    time.add_argument("--physical-endpoint", action="store_true", help="Use the drawdown time specified in Table 2")
    parser.add_argument("--mesh", type=Path, default=ROOT / "GeoStudio/mesh/prediction_nodes_6601.csv")
    parser.add_argument("--extended", action="store_true", help="Use the extended evaluation used in Appendix F.2")
    parser.add_argument("--output", type=Path, required=True, help="Output .npz file")
    args = parser.parse_args()
    if args.physical_endpoint:
        schedules = {case["rate_m_d"]: case["day"] for case in drawdown_cases()}
        if args.direction != "drawdown" or args.rate not in schedules:
            parser.error("--physical-endpoint requires drawdown at 0.8, 2.7, 4.5 or 4.7 m/d.")
        args.day = schedules[args.rate]
        args.extended = args.day * args.rate > 30 + 1e-10
    if args.rate <= 0 or args.day < 0:
        parser.error("Rate must be positive and day must be nonnegative.")
    if args.output.suffix.lower() != ".npz":
        parser.error("Use .npz for the output filename.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result = predict(args.model, args.direction, args.rate, args.day, args.mesh, args.extended)
    np.savez_compressed(args.output, **result, day=args.day, rate_m_d=args.rate, direction=args.direction)
    print(f"{args.output} ({len(result['node_id'])} nodes)")


if __name__ == "__main__":
    main()

