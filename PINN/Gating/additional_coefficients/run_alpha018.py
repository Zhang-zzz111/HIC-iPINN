import argparse
import csv
import json
import os
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
base = Path(os.environ.get("HIC_GATING_OUTPUT", ROOT.parents[2] / "outputs/gating"))
os.environ["HIC_GATING_OUTPUT"] = str(base.resolve() / "alpha018")

import run_sensitivity as study
import recompute_cumulative_mass as mass

study.VARIANTS = (("exp", .18),)
EXPECTED = {study.run_id(d, "exp", .18, s) for d in study.DIRECTIONS for s in study.SEEDS}
METRICS = (
    "pressure_RMSE_m", "pressure_MAE_m", "phreatic_RMSE_m",
    "PDE_mean_abs_per_day", "cumulative_MB_percent",
)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def verify():
    mass.verify()
    for rid in sorted(EXPECTED):
        _, _, config = mass.load_model(rid)
        assert config["alpha"] == .18 and config["switch"] == "exp"
        assert study.run_id(config["direction"], "exp", .18, config["seed"]) == rid


def combine():
    results = [read(p) for p in sorted((study.OUTPUT / "runs").glob("*/result.json"))]
    budgets = {r["run_id"]: r for r in read(study.OUTPUT / "mass_balance_cumulative/per_run_results.json")}
    expected = {study.run_id(d, "exp", .18, s) for d in study.DIRECTIONS for s in study.SEEDS}
    assert {r["run_id"] for r in results} == set(budgets) == expected
    rows = []
    for result in results:
        budget = budgets[result["run_id"]]
        assert result["status"] == "complete" and result["alpha"] == .18
        rows.append({
            **{k: result[k] for k in ("run_id", "direction", "switch", "alpha", "seed",
                                       "best_epoch", "best_validation_score", "train_seconds")},
            **{k: result[k] for k in METRICS if k != "cumulative_MB_percent"},
            "cumulative_MB_percent": 100 * budget["sensitivity_30m_mean_dimensionless"],
            "mass_space_time_checks_passed": budget["all_space_time_checks_passed"],
        })
    summarize(rows)


def summarize(rows):
    assert len(rows) == len(EXPECTED) and {r["run_id"] for r in rows} == EXPECTED
    summaries = []
    for direction in study.DIRECTIONS:
        group = [row for row in rows if row["direction"] == direction]
        assert len(group) == 3
        summary = {"direction": direction, "switch": "exp", "alpha": .18, "n": 3}
        for key in METRICS:
            values = [row[key] for row in group]
            summary[key + "_mean"] = statistics.mean(values)
            summary[key + "_sample_std"] = statistics.stdev(values)
        summary["mass_space_time_checks_passed"] = all(r["mass_space_time_checks_passed"] for r in group)
        summaries.append(summary)
    study.save_json(study.OUTPUT / "alpha018_final_results.json", {"runs": rows, "summary": summaries})
    study.save_csv(study.OUTPUT / "alpha018_summary_mean_sample_std.csv", summaries)
    study.save_csv(study.OUTPUT / "alpha018_individual_results.csv", rows)


def pipeline():
    study.batch()
    if read(study.OUTPUT / "batch_status.json")["status"] != "complete":
        return
    mass.batch()
    combine()


def archived_summary():
    with (ROOT / "alpha018_individual_results.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        for key in (*METRICS, "alpha", "best_validation_score", "train_seconds"):
            row[key] = float(row[key])
        for key in ("seed", "best_epoch"):
            row[key] = int(row[key])
        row["mass_space_time_checks_passed"] = row["mass_space_time_checks_passed"] == "True"
    summarize(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("verify", "pipeline", "summarize"))
    args = parser.parse_args()
    if args.command == "verify":
        verify()
    elif args.command == "pipeline":
        pipeline()
    else:
        archived_summary()
