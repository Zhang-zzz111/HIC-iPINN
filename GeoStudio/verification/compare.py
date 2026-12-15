import argparse
import csv
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def errors(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        pairs = [(float(row["head_a_m"]), float(row["head_b_m"])) for row in csv.DictReader(stream)]
    delta = [abs(a - b) for a, b in pairs]
    if not delta or not all(map(math.isfinite, delta)):
        raise ValueError("Provide finite pressure heads at matching locations.")
    return sum(delta) / len(delta), math.sqrt(sum(x*x for x in delta) / len(delta)), max(delta)


def summarize():
    with (ROOT / "Table_D.2.csv").open(encoding="utf-8", newline="") as stream:
        profiles = list(csv.reader(stream))[1:]
    with (ROOT / "Table_D.4.csv").open(encoding="utf-8", newline="") as stream:
        fields = list(csv.reader(stream))[1:]
    print("Celia benchmark, RMSE (m):", [float(row[-2]) for row in profiles])
    print("Finest resolution, maximum difference (m):", profiles[-1][-1])
    for method in ("Mesh", "Time step"):
        rows = [row for row in fields if row[3] == method]
        pairs = list(zip(rows[::2], rows[1::2]))
        for col, metric in [(-2, "MAE"), (-1, "RMSE")]:
            reduced = sum(float(b[col]) < float(a[col]) for a, b in pairs)
            print(f"{method}: {metric} decreased in {reduced}/{len(pairs)} cases")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pairs", type=Path)
    args = parser.parse_args()
    if args.pairs:
        mae, rmse, maximum = errors(args.pairs)
        print(f"MAE {mae:.9g} m, RMSE {rmse:.9g} m, maximum {maximum:.9g} m")
    else:
        summarize()
