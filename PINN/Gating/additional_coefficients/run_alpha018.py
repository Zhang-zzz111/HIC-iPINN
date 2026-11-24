"""Isolated alpha=0.18 extension of the completed Appendix D sensitivity study.

Reuse the exact scientific trainer, frozen inputs, and cumulative-budget evaluator.
Only the exponential gate's alpha changes. No previous run is overwritten.
"""
from __future__ import annotations

import argparse
import ast
import inspect
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time
import traceback

import torch
import run_sensitivity as study

ROOT = Path(__file__).resolve().parent
OLD = Path(r"G:\Software\Pycharm\Project1\开关灵敏度分析_20261108")
LATEST = Path(r"G:\UBZ\Journal of Hydrology\审稿意见10_下降新边界灵敏度_20261114")
REFERENCES = {"rise": OLD, "drawdown": LATEST}
N_RUNS = 6
METRICS = (
    "pressure_RMSE_m", "pressure_MAE_m", "phreatic_RMSE_m",
    "PDE_mean_abs_per_day", "cumulative_MB_percent",
)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def audit_functions(reference, candidate, exceptions=()):
    def functions(path):
        tree = ast.parse(Path(path).read_text(encoding="utf-8-sig"))
        return {n.name: ast.dump(n, include_attributes=False) for n in tree.body
                if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
    old, new = functions(reference), functions(candidate)
    assert old.keys() == new.keys(), "Scientific helper function inventory changed"
    for name in old:
        if name not in exceptions:
            assert old[name] == new[name], f"Unexpected function change: {name}"
    return sorted(set(old) - set(exceptions))


def verify():
    assert not (ROOT / "preflight.json").exists(), "Existing verification must not be replaced"
    torch.set_num_threads(8)
    assert study.SEEDS == (2025, 2026, 2027)
    assert study.DIRECTIONS == ("rise", "drawdown")
    assert study.VARIANTS == (("exp", .18),)
    unchanged_training_functions = audit_functions(
        LATEST / "run_sensitivity.py", ROOT / "run_sensitivity.py", ("load_source",))
    unchanged_budget_functions = audit_functions(
        LATEST / "recompute_cumulative_mass.py", ROOT / "recompute_cumulative_mass.py",
        ("record_basis", "main"))
    protected = {Path(row["path"]) for row in read(LATEST / "provenance/protected_originals.json")}
    protected.update(p for p in LATEST.rglob("*") if p.is_file()
                     and (p.suffix in {".py", ".pt"} or p.name in {
                         "config.json", "result.json", "combined_final_results.json",
                         "combined_summary_mean_sample_std.csv"}))
    direction_records = []
    for direction in study.DIRECTIONS:
        reference = REFERENCES[direction]
        source = ROOT / "sources" / f"hic_{direction}.py"
        cache = ROOT / "data_cache" / f"{direction}.pt"
        original_source = reference / "sources" / source.name
        original_cache = reference / "data_cache" / cache.name
        assert study.sha(source) == study.sha(original_source)
        assert study.sha(cache) == study.sha(original_cache)
        model_module, _ = study.load_source(direction)
        bundle = torch.load(cache, map_location="cpu", weights_only=False)
        assert bundle["source_sha256"] == study.sha(source)
        assert bundle["steady_sha256"] == study.sha(model_module.STEADY_CKPT_PATH)
        assert bundle["kwargs"]["epochs"] == 30000
        assert model_module.device.type == "cuda"
        model_module.T_MAX = bundle["tmax"]
        actual = {k: p.default for k, p in inspect.signature(
            model_module.train_spacetime_causal).parameters.items()
                  if p.default is not inspect.Parameter.empty}
        actual.update(bundle["kwargs"])
        actual = {k: v for k, v in actual.items()
                  if not k.startswith("preloaded_") and k != "ckpt_dir"}
        actual = json.loads(json.dumps(actual))
        for seed in study.SEEDS:
            original_run = reference / "runs" / study.run_id(direction, "exp", .24, seed)
            config = read(original_run / "config.json")
            previous = {k: v for k, v in config["training_hyperparameters"].items()
                        if k != "ckpt_dir"}
            assert actual == previous, f"Training setting differs: {direction}/{seed}"
            assert config["data_bundle_sha256"] == study.sha(cache)
            assert config["source_sha256"] == study.sha(source)
            assert config["steady_sha256"] == bundle["steady_sha256"]
            assert config["pytorch"] == torch.__version__
            assert config["gpu"] == torch.cuda.get_device_name()
        original_gate = study.install_switch(model_module, "exp", .18)
        study.gate_checks(model_module, original_gate, "exp", .18)
        protected.update((original_source, original_cache, Path(model_module.STEADY_CKPT_PATH)))
        test_summary = study.cache_summary(bundle["test"])
        direction_records.append({
            "direction": direction,
            "reference_study": str(reference),
            "source_sha256": study.sha(source),
            "data_bundle_sha256": study.sha(cache),
            "steady_sha256": bundle["steady_sha256"],
            "source_byte_identical": True,
            "frozen_inputs_byte_identical": True,
            "training_hyperparameters_identical_except_output_directory": True,
            "training_hyperparameters": actual,
            "test_speeds": sorted(bundle["test"]),
            "test_days": {k: v["days"] for k, v in test_summary.items()},
            "test_point_counts": sorted({int(n) for v in test_summary.values()
                                          for n in v["points"].values()}),
        })
        assert direction_records[-1]["test_point_counts"] == [6601]
        del model_module, bundle
        torch.cuda.empty_cache()
    frozen_inputs = [ROOT / "run_sensitivity.py", ROOT / "recompute_cumulative_mass.py",
                     ROOT / "run_alpha018.py", ROOT / "provenance/approved_mass_calculation_basis.json"]
    frozen_inputs.extend((ROOT / "sources").glob("*.py"))
    frozen_inputs.extend((ROOT / "data_cache").glob("*.pt"))
    study.save_json(ROOT / "provenance/protected_originals.json", [
        {"path": str(p), "sha256": study.sha(p)} for p in sorted(protected)])
    study.save_json(ROOT / "provenance/frozen_trial_inputs.json", [
        {"path": str(p), "sha256": study.sha(p)} for p in sorted(frozen_inputs)])
    study.save_json(ROOT / "preflight.json", {
        "status": "passed", "verified_at": study.now(), "alpha": .18,
        "switch": "exp", "seeds": list(study.SEEDS), "new_training_runs": N_RUNS,
        "epochs_per_run": 30000, "fresh_transient_training": True,
        "initial_field_retrained": False, "old_results_overwritten": False,
        "unchanged_training_functions": unchanged_training_functions,
        "unchanged_cumulative_budget_functions": unchanged_budget_functions,
        "directions": direction_records,
        "accuracy_aggregation": {
            "pressure": "Pooled nodal RMSE within each rate, then equal-rate mean",
            "phreatic": "Mean of all available rate-day RMSE values",
            "PDE": "Equal weight across rates and seven normalized evaluation times",
            "cumulative_mass": "Ratio of time integrals over 0 to 30/abs(v), then equal-rate mean",
        },
        "gpu": torch.cuda.get_device_name(), "pytorch": torch.__version__,
    })
    print("[VERIFIED] Alpha=0.18 only; 6 fresh 30,000-epoch runs; original inputs and settings preserved.", flush=True)


def protect():
    for manifest in ("protected_originals.json", "frozen_trial_inputs.json"):
        for row in read(ROOT / "provenance" / manifest):
            if study.sha(row["path"]) != row["sha256"]:
                raise RuntimeError("Protected input or original changed: " + row["path"])


def execute(script, args, log_name):
    with (ROOT / log_name).open("a", encoding="utf-8") as stream:
        result = subprocess.run(
            [sys.executable, "-u", str(ROOT / script), *args], cwd=ROOT,
            env={**os.environ, "PYTHONIOENCODING": "utf-8", "MPLBACKEND": "Agg"},
            stdout=stream, stderr=subprocess.STDOUT,
        )
    if result.returncode:
        raise RuntimeError(f"{script} exited with {result.returncode}; see {log_name}")


def combine():
    results = [read(p) for p in sorted((ROOT / "runs").glob("*/result.json"))]
    budgets = {r["run_id"]: r for r in read(ROOT / "mass_balance_cumulative/per_run_results.json")}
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
    baseline = [row for row in read(LATEST / "combined_final_results.json")["summary"]
                if row["switch"] == "exp" and row["alpha"] == .12]
    study.save_json(ROOT / "alpha018_final_results.json", {
        "runs": rows, "summary": summaries, "alpha012_reference_only": baseline,
        "mass_horizon": "0 to 30/abs(v)",
        "mass_formula": "100 * integral(abs(Sdot+sum(Qb))) / integral(abs(Sdot)+sum(abs(Qb)))",
        "old_instantaneous_MB_fields_not_used": True,
        "constitutive_functions": "unchanged training functions",
        "finished_at": study.now(),
    })
    study.save_csv(ROOT / "alpha018_summary_mean_sample_std.csv", summaries)
    study.save_csv(ROOT / "alpha018_individual_results.csv", rows)
    return all(row["mass_space_time_checks_passed"] for row in rows)


def pipeline():
    start = study.now()
    tic = time.perf_counter()
    lock = ROOT / "pipeline.lock"
    with lock.open("x", encoding="utf-8") as stream:
        stream.write(str(os.getpid()))
    try:
        assert read(ROOT / "preflight.json")["status"] == "passed"
        protect()
        study.save_json(ROOT / "pipeline_status.json", {
            "status": "training", "started_at": start, "pid": os.getpid(),
            "alpha": .18, "new_runs": N_RUNS, "epochs_per_run": 30000,
            "directions": list(study.DIRECTIONS), "seeds": list(study.SEEDS),
        })
        execute("run_sensitivity.py", ["batch"], "training_queue.log")
        state = read(ROOT / "batch_status.json")
        if state["status"] != "complete" or state["completed"] != N_RUNS:
            raise RuntimeError("Training is stopped or incomplete; no final results issued")
        protect()
        study.save_json(ROOT / "pipeline_status.json", {
            "status": "cumulative_mass_evaluation", "started_at": start,
            "updated_at": study.now(), "completed_trainings": N_RUNS,
        })
        execute("recompute_cumulative_mass.py", ["batch"], "cumulative_mass.log")
        passed = combine()
        protect()
        study.save_json(ROOT / "pipeline_status.json", {
            "status": "complete" if passed else "complete_with_mass_quadrature_flags",
            "started_at": start, "finished_at": study.now(),
            "elapsed_seconds": time.perf_counter() - tic,
            "completed_trainings": N_RUNS, "mass_cases": 24,
            "all_mass_checks_passed": passed, "protected_originals_unchanged": True,
        })
        print("[COMPLETE] Alpha=0.18: 6 trainings and 24 cumulative-budget cases.", flush=True)
    except Exception as exc:
        study.save_json(ROOT / "pipeline_status.json", {
            "status": "failed", "started_at": start, "failed_at": study.now(),
            "error": str(exc), "traceback": traceback.format_exc(),
        })
        raise
    finally:
        lock.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("verify", "pipeline", "summarize"))
    args = parser.parse_args()
    if args.command == "verify":
        verify()
    elif args.command == "pipeline":
        pipeline()
    else:
        combine()
