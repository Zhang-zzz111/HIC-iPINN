"""Run the six extended rate and amplitude cases in Appendix F.2."""
import argparse
import csv
from pathlib import Path

import numpy as np

from predict import ROOT, predict

MODELS = ("HIC-iPINN", "MLP", "XGBoost", "XPINN-Spatial", "XPINN-Temporal")
CASES = ((0.5, 60), (5.5, 5), (4.5, 8))


def evaluate(model, direction, rate, day, output):
    case = f"{direction}_{rate}_day{day}"
    grid = ROOT / "GeoStudio/mesh/prediction_nodes_6601.csv"
    fields = predict(model, direction, rate, day, grid, extended=True)
    with np.load(ROOT / "GeoStudio/benchmark/extended" / f"{case}.npz") as ref:
        if not np.array_equal(fields["node_id"], ref["node_id"]):
            raise ValueError(f"Reference node order differs for {case}")
        pressure_mae = np.abs(fields["predicted_psi"] - ref["reference_psi"]).mean()
        x, z = fields["predicted_line_x"], fields["predicted_line_z"]
        valid = np.isfinite(x) & np.isfinite(z)
        xx, zz = ref["line_x"], ref["line_z"]
        support = np.isfinite(zz) & (xx >= x[valid].min()) & (xx <= x[valid].max())
        interpolated = np.interp(xx[support], x[valid], z[valid])
        phreatic_mae = np.abs(interpolated - zz[support]).mean()
    path = output / model / f"{case}.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **fields, rate_m_d=rate, day=day, reference_line_mask=support)
    return dict(model=model, direction=direction, rate_m_d=rate, day=day,
                pressure_MAE_m=float(pressure_mae), phreatic_MAE_m=float(phreatic_mae))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/extended")
    args = parser.parse_args()
    rows = [evaluate(model, direction, rate, day, args.output)
            for model in ([args.model] if args.model else MODELS)
            for direction in ("rise", "drawdown") for rate, day in CASES]
    with (args.output / "metrics.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
