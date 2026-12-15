import csv
from math import ceil
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parent


def read(name):
    with (ROOT / name).open(newline="") as stream:
        return list(csv.DictReader(stream))


def main():
    runs = read("inference_runs.csv")
    costs = {r["component"]: float(r["seconds"]) for r in read("cost_inputs.csv")}
    def totals(key):
        return [sum(float(r[key]) for r in runs if int(r["repeat"]) == i) for i in range(1, 6)]

    reference, rise, drawdown = map(totals, ("reference_rise_s", "rise_s", "drawdown_s"))
    scale = mean(reference) / mean(rise)
    estimates = [r + scale * d for r, d in zip(reference, drawdown)]
    for i, (r, d, estimate) in enumerate(zip(rise, drawdown, estimates), 1):
        print(f"Run {i}  measured {r + d:.6f} s  calibrated {estimate:.6f} s")
    online = mean(estimates)
    offline = sum(float(r["rise_s"]) + float(r["drawdown_s"]) for r in read("offline_runs.csv"))
    print(f"Rise calibration factor {scale:.8f}")
    print(f"Estimated inference {online:.3f} ± {stdev(estimates):.3f} s")
    print(f"Offline {offline:.2f} s  Total {offline + online:.2f} s")
    for name in ("geostudio", "comsol"):
        seconds = costs[name + "_80"]
        setup = costs["solver_setup"]
        count = ceil(80 * (offline - setup) / (seconds - online))
        print(f"{name}  total {seconds + setup:.2f} s  speedup {seconds / online:.2f}  break-even {count}")


if __name__ == "__main__":
    main()
