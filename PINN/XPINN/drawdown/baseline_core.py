"""Method-faithful spatial and temporal XPINN baselines for HIC-iPINN.

The module reuses the governing equation, hydraulic constitutive laws, geometry,
sparse-data readers, phreatic-line loss, and evaluation routines from the submitted
rise/drawdown programs. Both comparison models directly predict complete pressure
head and impose one deduplicated sparse Day-0 pressure snapshot as an ordinary soft
initial-condition loss. They do not use a teacher network, embed the initial field,
learn an increment, or use a hard time gate.

Public-method provenance:
* spatial mode is XPINN-Spatial: four jointly trained spatial subnetworks with
  solution, Richards-residual, and Darcy-normal-flux interface continuity;
* temporal mode is XPINN-Temporal: four jointly trained temporal subnetworks
  with solution and Richards-residual interface continuity.
"""

from __future__ import annotations

from pathlib import Path as _PaperPath
_PAPER_ROOT = _PaperPath(__file__).resolve().parents[3]


import argparse
import copy
import importlib.util
import json
import math
import os
import pickle
import random
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F


HERE = Path(__file__).resolve().parent
DATA_ROOT = Path(str(_PAPER_ROOT / 'GeoStudio/fields'))
DEFAULT_EVALUATION_SEED = 314159
PROTOCOL_VERSION = "xpinn_fair_alignment_v8_fixed_baseline_selection_20260719"
VALIDATION_PROGRESS_FRACTIONS = (0.1, 0.5, 0.9)
VALIDATION_EVERY = 600
TIME_CURRICULUM_START_DAY = 1.0
TIME_CURRICULUM_RAMP_EPOCHS = 9000
DATA_DELAY_EPOCHS = 1500
DATA_RAMP_EPOCHS = 3000
BEST_UPDATE_MIN_TCAP_FRAC = 0.98
INTERFACE_HEAD_MEAN_TOL_M = 0.10
INTERFACE_HEAD_MAX_TOL_M = 0.50
INTERFACE_ROUTE_ATOL = 1e-7
RISE_DATA_FAC_PRE_FULL_CAP = 0.55
EXPOSED_DELAY_EPOCHS = 600
EXPOSED_RAMP_EPOCHS = 6000
EXPOSED_MIN_FACTOR = 0.40


@dataclass(frozen=True)
class DirectionConfig:
    direction: str
    source_file: Path
    train_field_root: Path
    train_phreatic_root: Path
    prediction_field_root: Path
    prediction_phreatic_root: Path
    amplitude_field_root: Path
    amplitude_phreatic_root: Path
    train_rates: tuple[float, ...] = (1.0, 2.0, 3.0)
    validation_rates: tuple[float, ...] = (1.5, 2.5)
    prediction_rates: tuple[float, ...] = (0.8, 2.7, 4.5, 4.7)
    epochs: int = 30000
    n_pde: int = 4000
    n_bc: int = 1024
    n_field: int = 128
    field_rates_per_epoch: int = 2
    phreatic_rates_per_epoch: int = 2
    phreatic_days_per_rate: int = 2
    w_left: float = 20.0
    w_exposed: float = 15.0
    w_top: float = 2.0
    w_bed: float = 2.0
    w_field: float = 10.0
    w_phreatic: float = 8.0
    w_ic: float = 10.0
    w_interface_head: float = 10.0
    w_interface_flux: float = 1.0


def make_direction_config(direction: str) -> DirectionConfig:
    direction = direction.lower().strip()
    if direction == "rise":
        transient = DATA_ROOT / "rise" / "瞬态渗流场"
        return DirectionConfig(
            direction="rise",
            source_file=HERE / "hic_rise_source.py",
            train_field_root=transient / "训练及验证集数据" / "压力水头数据",
            train_phreatic_root=transient / "训练及验证集数据" / "浸润线数据",
            prediction_field_root=transient / "预测数据" / "压力水头数据",
            prediction_phreatic_root=transient / "预测数据" / "浸润线数据",
            amplitude_field_root=transient / "外推距离数据" / "压力水头数据",
            amplitude_phreatic_root=transient / "外推距离数据" / "浸润线数据",
            n_pde=6000,
            n_field=128,
            field_rates_per_epoch=2,
            phreatic_rates_per_epoch=3,
            phreatic_days_per_rate=2,
            w_left=30.0,
            w_field=8.0,
        )
    if direction == "drawdown":
        transient = DATA_ROOT / "drawdown" / "瞬态渗流场"
        return DirectionConfig(
            direction="drawdown",
            source_file=HERE / "hic_drawdown_source.py",
            train_field_root=transient / "训练及验证数据" / "压力水头数据",
            train_phreatic_root=transient / "训练及验证数据" / "浸润线数据",
            prediction_field_root=transient / "预测数据" / "压力水头数据",
            prediction_phreatic_root=transient / "预测数据" / "浸润线数据",
            amplitude_field_root=transient / "外推距离数据" / "压力水头数据",
            amplitude_phreatic_root=transient / "外推距离数据" / "浸润线数据",
            n_pde=4000,
            n_field=-1,
            field_rates_per_epoch=3,
            phreatic_rates_per_epoch=2,
            phreatic_days_per_rate=3,
            w_left=20.0,
            w_field=10.0,
        )
    raise ValueError("direction must be 'rise' or 'drawdown'")


def load_source(config: DirectionConfig):
    name = f"hic_source_{config.direction}"
    spec = importlib.util.spec_from_file_location(name, config.source_file)
    if spec is None or spec.loader is None:
        raise ImportError(config.source_file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _rate_from_name(name: str) -> float | None:
    match = re.search(r"([0-9]+(?:\.[0-9]+)?)\s*md", name, flags=re.IGNORECASE)
    return float(match.group(1)) if match else None


def _scan_rate_directories(root: Path) -> dict[float, Path]:
    out: dict[float, Path] = {}
    if not root.is_dir():
        return out
    for path in root.iterdir():
        if not path.is_dir():
            continue
        rate = _rate_from_name(path.name)
        if rate is not None:
            out[float(rate)] = path
    return out


def _load_prediction_phreatic(src, config: DirectionConfig) -> dict[float, dict[int, Any]]:
    """Parse both `上升0.8.csv` and `库水位上升0.8md.csv` naming styles."""
    result: dict[float, dict[int, Any]] = {}
    for root, is_amplitude in (
        (config.prediction_phreatic_root, False),
        (config.amplitude_phreatic_root, True),
    ):
        if not root.is_dir():
            continue
        for path in root.rglob("*"):
            if path.suffix.lower() not in {".csv", ".xlsx", ".xls"}:
                continue
            rate = _rate_from_name(path.name)
            if rate is None:
                match = re.search(r"([0-9]+(?:\.[0-9]+)?)", path.stem)
                rate = float(match.group(1)) if match else None
            if rate is None or not any(abs(rate - target) <= 1e-6 for target in config.prediction_rates):
                continue
            try:
                day_cache = src.build_phreatic_cache_from_table(str(path))
            except Exception as exc:
                print(f"[WARN] Skip prediction phreatic file {path}: {exc}")
                continue
            merged = result.setdefault(float(rate), {})
            for day, value in day_cache.items():
                day = int(day)
                if is_amplitude and abs(float(rate) - 4.5) <= 1e-6 and day == 7:
                    merged[day] = value
                else:
                    merged.setdefault(day, value)
    return result


def _select_sparse_days(cache: dict[int, Any], fractions=(0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95)):
    if not cache:
        return cache
    days = sorted(int(day) for day in cache)
    if len(days) <= len(fractions):
        return cache
    end = max(days)
    selected = {min(days, key=lambda d: abs(d - round(frac * end))) for frac in fractions}
    if 0 in cache:
        selected.add(0)
    return {day: cache[day] for day in sorted(selected)}


def _sparse_field(src, cache: dict[int, Any], direction: str):
    if direction == "rise":
        x_targets = (1, 2, 3, 5, 8, 12, 16, 20, 30, 40, 60, 100, 200, 300, 380)
        z_fracs = (0.15, 0.35, 0.55, 0.70, 0.80, 0.88, 0.93, 0.97)
    else:
        x_targets = (1, 3, 5, 8, 12, 16, 20, 30, 40, 60, 100, 200, 300, 380)
        z_fracs = (0.15, 0.35, 0.55, 0.75, 0.90)
    return src.sparsify_field_cache_by_xz(
        cache, x_targets=x_targets, x_tol=3.0, z_mode="fraction", z_fracs=z_fracs
    )


@dataclass
class DataBundle:
    initial_field: Any
    initial_source_rate: float
    train_field: dict[float, dict[int, Any]]
    validation_field: dict[float, dict[int, Any]]
    train_phreatic: dict[float, dict[int, Any]]
    validation_phreatic: dict[float, dict[int, Any]]
    prediction_field: dict[float, dict[int, Any]]
    prediction_phreatic: dict[float, dict[int, Any]]


def _filter_prediction_horizon(bundle: DataBundle, config: DirectionConfig) -> None:
    """Match the manuscript test times; only 4.5 m/d includes Day-7 amplitude extrapolation."""
    for rate in config.prediction_rates:
        max_day = 7 if abs(rate - 4.5) <= 1e-9 else int(math.floor(30.0 / rate))
        if rate in bundle.prediction_field:
            bundle.prediction_field[rate] = {
                int(day): value for day, value in bundle.prediction_field[rate].items() if int(day) <= max_day
            }
        if rate in bundle.prediction_phreatic:
            bundle.prediction_phreatic[rate] = {
                int(day): value for day, value in bundle.prediction_phreatic[rate].items() if int(day) <= max_day
            }


def build_data_bundle(src, config: DirectionConfig) -> DataBundle:
    for required in (config.train_field_root, config.train_phreatic_root):
        if not required.exists():
            raise FileNotFoundError(required)

    case_dirs = _scan_rate_directories(config.train_field_root)
    train_field: dict[float, dict[int, Any]] = {}
    validation_field: dict[float, dict[int, Any]] = {}
    for rate in config.train_rates + config.validation_rates:
        if rate not in case_dirs:
            raise FileNotFoundError(f"Missing field case rate={rate:g} under {config.train_field_root}")
        cache = src.build_field_cache_from_excels(
            str(case_dirs[rate]), sheet_name=0, filename_day_regex=r"day\s*([0-9]+)",
            value_is_total_head=False, value_is_kpa=False, validate_total_head=True,
        )
        cap = int(math.floor(30.0 / rate))
        cache = {int(day): value for day, value in cache.items() if int(day) <= cap}
        if rate in config.train_rates:
            train_field[rate] = _sparse_field(src, _select_sparse_days(cache), config.direction)
        else:
            validation_field[rate] = cache

    initial_source_rate = float(config.train_rates[0])
    if 0 not in train_field.get(initial_source_rate, {}):
        raise AssertionError(
            f"The designated initial-condition source rate={initial_source_rate:g} has no Day-0 pressure snapshot"
        )
    initial_field = copy.deepcopy(train_field[initial_source_rate][0])

    def canonical_day0(entry: Any) -> np.ndarray:
        x, z, psi = (np.asarray(entry[index], dtype=float).reshape(-1) for index in range(3))
        rows = np.column_stack((x, z, psi))
        return rows[np.lexsort((rows[:, 2], rows[:, 1], rows[:, 0]))]

    reference_day0 = canonical_day0(initial_field)
    for rate in config.train_rates:
        if 0 not in train_field.get(float(rate), {}):
            raise AssertionError(f"Training rate={rate:g} has no Day-0 pressure snapshot")
        candidate = canonical_day0(train_field[float(rate)][0])
        if candidate.shape != reference_day0.shape or not np.allclose(
            candidate, reference_day0, rtol=0.0, atol=1e-6
        ):
            raise AssertionError(
                f"Day-0 pressure snapshots are not identical across training rates; rate={rate:g}"
            )
        train_field[float(rate)].pop(0)

    requested_ph_rates = list(config.train_rates + config.validation_rates)
    if config.direction == "drawdown":
        requested_ph_rates = [-rate for rate in requested_ph_rates]
    all_ph_raw = src.build_phreatic_cache_multi_from_folder(
        str(config.train_phreatic_root),
        restrict_vs=requested_ph_rates, verbose=True,
    )
    all_ph = {abs(float(rate)): cache for rate, cache in all_ph_raw.items()}
    train_phreatic: dict[float, dict[int, Any]] = {}
    validation_phreatic: dict[float, dict[int, Any]] = {}
    for rate in config.train_rates:
        cache = all_ph.get(rate, {})
        cap = int(math.floor(30.0 / rate))
        cache = {int(day): value for day, value in cache.items() if int(day) <= cap}
        train_phreatic[rate] = _select_sparse_days(cache)
        train_phreatic[rate].pop(0, None)
    for rate in config.validation_rates:
        validation_phreatic[rate] = all_ph.get(rate, {})

    prediction_field: dict[float, dict[int, Any]] = {}
    pred_dirs = _scan_rate_directories(config.prediction_field_root)
    amp_dirs = _scan_rate_directories(config.amplitude_field_root)
    for rate in config.prediction_rates:
        merged: dict[int, Any] = {}
        if rate in pred_dirs:
            merged.update(src.build_field_cache_from_excels(str(pred_dirs[rate]), validate_total_head=True))
        if rate in amp_dirs:
            # Only 4.5 m/d Day7 is the designated amplitude-extrapolation case.
            amplitude = src.build_field_cache_from_excels(str(amp_dirs[rate]), validate_total_head=True)
            for day, value in amplitude.items():
                day = int(day)
                if abs(rate - 4.5) <= 1e-6 and day == 7:
                    merged[day] = value
                else:
                    merged.setdefault(day, value)
        prediction_field[rate] = merged

    prediction_phreatic = _load_prediction_phreatic(src, config)

    bundle = DataBundle(
        initial_field=initial_field,
        initial_source_rate=initial_source_rate,
        train_field=train_field,
        validation_field=validation_field,
        train_phreatic=train_phreatic,
        validation_phreatic=validation_phreatic,
        prediction_field=prediction_field,
        prediction_phreatic=prediction_phreatic,
    )
    _filter_prediction_horizon(bundle, config)
    return bundle


def load_or_build_data_bundle(src, config: DirectionConfig) -> DataBundle:
    """Cache parsed Excel/CSV arrays; never caches model predictions or test tuning."""
    cache_path = HERE / "data_cache" / f"{config.direction}_bundle_v8_clean_ic.pkl"
    cache_path.parent.mkdir(parents=True, exist_ok=True)

    def write_atomic(bundle: DataBundle) -> None:
        temporary = cache_path.with_name(f"{cache_path.name}.tmp.{os.getpid()}")
        try:
            with temporary.open("wb") as stream:
                pickle.dump(bundle, stream, protocol=pickle.HIGHEST_PROTOCOL)
            os.replace(temporary, cache_path)
        finally:
            if temporary.exists():
                temporary.unlink()

    if cache_path.exists():
        try:
            with cache_path.open("rb") as stream:
                bundle = pickle.load(stream)
            # Older parsed caches may predate the robust prediction-file name parser.
            missing = [rate for rate in config.prediction_rates if rate not in bundle.prediction_phreatic]
            if missing:
                repaired = _load_prediction_phreatic(src, config)
                bundle.prediction_phreatic.update(repaired)
                write_atomic(bundle)
                print(f"[INFO] Repaired prediction phreatic cache; rates={sorted(repaired)}")
            _filter_prediction_horizon(bundle, config)
            print(f"[INFO] Loaded parsed data cache: {cache_path}")
            return bundle
        except (EOFError, OSError, pickle.UnpicklingError, AttributeError) as exc:
            print(f"[WARN] Parsed cache is incomplete or obsolete; rebuilding atomically: {exc}")
    bundle = build_data_bundle(src, config)
    write_atomic(bundle)
    print(f"[INFO] Wrote parsed data cache: {cache_path}")
    return bundle


def _rate_key(rate: float) -> str:
    return f"{float(rate):g}"


def _sorted_days(cache: dict[int, Any] | None) -> list[int]:
    return sorted(int(day) for day in (cache or {}))


def validation_days_and_weights(src, config: DirectionConfig, bundle: DataBundle, rate: float,
                                *, s_range=(0.0, 1.0)) -> tuple[list[int], list[float], dict[str, Any]]:
    """Return the exact direction-specific validation protocol used by HIC-iPINN.

    Rise uses every available validation day with late-time weight ``1+s^2``.
    Drawdown uses the nearest available days to relative progress 0.1/0.5/0.9
    with equal day weights. Rates are averaged equally in both directions.
    """
    available = []
    for day in _sorted_days(bundle.validation_field.get(float(rate))):
        progress = abs(float(rate)) * float(day) / 30.0
        if float(s_range[0]) - 1e-9 <= progress <= float(s_range[1]) + 1e-9:
            available.append(int(day))
    if not available:
        return [], [], {"rule": "no_available_days", "available_days": []}

    if config.direction == "rise":
        selected = available
        weights = [1.0 + (abs(float(rate)) * float(day) / 30.0) ** 2 for day in selected]
        details = {
            "rule": "all_available_days",
            "day_weighting": "1+s^2",
            "available_days": available,
            "target_progress_fractions": None,
        }
    elif config.direction == "drawdown":
        amplitude = float(getattr(src, "DRAWDOWN_DH", 30.0))
        t_end = min(float(getattr(src, "T_MAX", 30.0)), amplitude / max(abs(float(rate)), 1e-12))
        targets = [max(0, int(round(float(frac) * t_end))) for frac in VALIDATION_PROGRESS_FRACTIONS]
        picked = [min(available, key=lambda day: (abs(int(day) - target), int(day))) for target in targets]
        selected = []
        for day in picked:
            if int(day) not in selected:
                selected.append(int(day))
        weights = [1.0] * len(selected)
        details = {
            "rule": "nearest_available_relative_progress",
            "day_weighting": "equal",
            "available_days": available,
            "target_progress_fractions": list(VALIDATION_PROGRESS_FRACTIONS),
            "target_days_before_nearest_match": targets,
        }
    else:
        raise ValueError(config.direction)
    details["selected_days"] = selected
    details["weights"] = weights
    return selected, weights, details


def build_comparison_protocol(src, config: DirectionConfig, bundle: DataBundle,
                              evaluation_seed: int = DEFAULT_EVALUATION_SEED) -> dict[str, Any]:
    """Build a machine-readable record of every data and evaluation choice."""
    validation: dict[str, Any] = {}
    for rate in config.validation_rates:
        _, _, details = validation_days_and_weights(src, config, bundle, float(rate))
        validation[_rate_key(rate)] = details

    prediction_cases = []
    prediction_by_rate: dict[str, Any] = {}
    for rate in config.prediction_rates:
        field_days = _sorted_days(bundle.prediction_field.get(float(rate)))
        phreatic_days = _sorted_days(bundle.prediction_phreatic.get(float(rate)))
        evaluated_days = list(field_days)
        prediction_by_rate[_rate_key(rate)] = {
            "pressure_truth_days": field_days,
            "phreatic_truth_days": phreatic_days,
            "evaluated_days": evaluated_days,
        }
        for day in evaluated_days:
            is_amplitude = abs(float(rate) - 4.5) <= 1e-9 and int(day) == 7
            prediction_cases.append({
                "direction": config.direction,
                "rate_m_per_d": float(rate),
                "day": int(day),
                "progress": abs(float(rate)) * float(day) / 30.0,
                "pressure_truth_available": int(day) in field_days,
                "phreatic_truth_available": int(day) in phreatic_days,
                "evaluation_class": "amplitude_extrapolation" if is_amplitude else "common_range",
                "included_in_primary_summary": bool(int(day) > 0 and not is_amplitude),
                "evaluation_seed": _case_evaluation_seed(evaluation_seed, config.direction, float(rate), int(day)),
            })

    def days_by_rate(cache: dict[float, dict[int, Any]]) -> dict[str, list[int]]:
        return {_rate_key(rate): _sorted_days(cache.get(float(rate))) for rate in sorted(cache)}

    return {
        "protocol_version": PROTOCOL_VERSION,
        "direction": config.direction,
        "data_partition": {
            "training_rates_m_per_d": list(config.train_rates),
            "validation_rates_m_per_d": list(config.validation_rates),
            "prediction_rates_m_per_d": list(config.prediction_rates),
            "sets_are_disjoint": True,
        },
        "training_data": {
            "initial_condition": {
                "type": "ordinary soft data loss",
                "source": "one deduplicated sparse Day-0 pressure snapshot",
                "source_rate_m_per_d": float(bundle.initial_source_rate),
                "teacher_network_used": False,
                "day0_pressure_retained_in_transient_pools": False,
                "day0_phreatic_retained_in_transient_pools": False,
                "rate_assignment": "random within the direction training range; target is rate-independent",
            },
            "pressure_days_after_sparse_selection": days_by_rate(bundle.train_field),
            "phreatic_days_after_sparse_selection": days_by_rate(bundle.train_phreatic),
            "pressure_root": str(config.train_field_root),
            "phreatic_root": str(config.train_phreatic_root),
            "sampling_alignment": {
                "shared_by_spatial_and_temporal": True,
                "date_sampling": "with replacement, matching direction-specific HIC source",
                "time_curriculum": {
                    "start_day": TIME_CURRICULUM_START_DAY,
                    "ramp_epochs": TIME_CURRICULUM_RAMP_EPOCHS,
                    "data_delay_epochs": DATA_DELAY_EPOCHS,
                    "data_ramp_epochs": DATA_RAMP_EPOCHS,
                    "rise_data_factor_pre_full_time_cap": RISE_DATA_FAC_PRE_FULL_CAP,
                    "exposed_boundary_delay_epochs": EXPOSED_DELAY_EPOCHS,
                    "exposed_boundary_ramp_epochs": EXPOSED_RAMP_EPOCHS,
                    "exposed_boundary_min_factor": EXPOSED_MIN_FACTOR,
                },
                "rise_pressure_sampler": {
                    "psi_band": 2.0, "left_x_max_m": 80.0,
                    "left_strip_ratio": 0.20, "waterline_ratio": 0.20,
                    "waterline_z_band_m": 18.0,
                    "left_boundary_x_tolerance_m": 8.0,
                    "left_boundary_unsaturated_ratio": 0.20,
                    "left_boundary_z_band_m": 35.0,
                    "dry_ratio": 0.35, "dry_x_max_m": 60.0,
                    "dry_z_above_min_m": 4.0, "dry_z_above_max_m": 28.0,
                    "model_specific_hard_mining": True,
                },
                "phreatic_sampler": {
                    "left_x_max_m": 30.0, "left_ratio": 0.60,
                    "rise_force_front_points": 8,
                    "drawdown_force_front_points": 0,
                },
            },
        },
        "validation": {
            "checkpoint_metric": "pressure-head MAE (metres), matching the existing HIC-iPINN selection rule",
            "reported_monitor_metrics": ["pressure-head MAE", "phreatic-line MAE"],
            "phreatic_line_used_for_selection": False,
            "best_update_min_time_coverage_fraction": BEST_UPDATE_MIN_TCAP_FRAC,
            "checkpoint_interval_global_updates": VALIDATION_EVERY,
            "rate_aggregation": "equal arithmetic mean",
            "prediction_labels_used_for_selection": False,
            "interface_acceptance": {
                "best_checkpoint_requires_pass": False,
                "adjacent_raw_subnetwork_head_mean_tolerance_m": INTERFACE_HEAD_MEAN_TOL_M,
                "adjacent_raw_subnetwork_head_max_tolerance_m": INTERFACE_HEAD_MAX_TOL_M,
                "role": "diagnostic only; never blocks validation-based checkpoint selection",
                "residual_and_flux_jumps": "recorded for audit; not used as checkpoint score or gate",
            },
            "rates": validation,
        },
        "prediction_evaluation": {
            "rates": prediction_by_rate,
            "cases": prediction_cases,
            "pressure_truth_root": str(config.prediction_field_root),
            "phreatic_truth_root": str(config.prediction_phreatic_root),
            "amplitude_pressure_truth_root": str(config.amplitude_field_root),
            "amplitude_phreatic_truth_root": str(config.amplitude_phreatic_root),
            "pressure_metrics": ["MAE", "RMSE"],
            "pressure_nodes": "all reference field nodes for each evaluated day",
            "phreatic_metrics": ["MAE", "RMSE"],
            "phreatic_grid": {"n_x": 401, "n_z": 801, "front_x_max_m": 80.0},
            "primary_summary": {
                "exclude_day0": True,
                "exclude_4.5_m_per_d_day7": True,
                "within_rate_aggregation": "unweighted arithmetic mean over evaluated days",
                "across_rate_aggregation": "equal arithmetic mean over rates",
            },
            "amplitude_summary": "4.5 m/d Day7 reported separately",
            "physical_diagnostic_points": {"domain": 4096, "boundary": 1024},
            "evaluation_seed_base": int(evaluation_seed),
        },
    }


def validate_comparison_protocol(src, config: DirectionConfig, bundle: DataBundle,
                                 evaluation_seed: int = DEFAULT_EVALUATION_SEED) -> dict[str, Any]:
    """Fail before training if the frozen data/evaluation protocol is inconsistent."""
    expected_train = {float(rate) for rate in config.train_rates}
    expected_val = {float(rate) for rate in config.validation_rates}
    expected_pred = {float(rate) for rate in config.prediction_rates}
    if expected_train & expected_val or expected_train & expected_pred or expected_val & expected_pred:
        raise AssertionError("Training, validation and prediction rate sets must be disjoint")

    checks = (
        ("training pressure", bundle.train_field, expected_train),
        ("training phreatic", bundle.train_phreatic, expected_train),
        ("validation pressure", bundle.validation_field, expected_val),
        ("prediction pressure", bundle.prediction_field, expected_pred),
        ("prediction phreatic", bundle.prediction_phreatic, expected_pred),
    )
    for label, cache, expected_rates in checks:
        missing = sorted(rate for rate in expected_rates if not cache.get(rate))
        if missing:
            raise AssertionError(f"Missing {label} data for rates={missing}")

    for rate in config.train_rates:
        cap = int(math.floor(30.0 / float(rate)))
        for cache in (bundle.train_field, bundle.train_phreatic):
            if 0 in _sorted_days(cache.get(float(rate))):
                raise AssertionError(f"Duplicate Day-0 information remains in a transient pool; rate={rate:g}")
            invalid = [day for day in _sorted_days(cache.get(float(rate))) if int(day) > cap]
            if invalid:
                raise AssertionError(f"Training horizon violation rate={rate:g}: days={invalid}")

    if bundle.initial_field is None:
        raise AssertionError("Missing deduplicated initial pressure snapshot")
    if not math.isclose(float(bundle.initial_source_rate), float(config.train_rates[0]), abs_tol=1e-12):
        raise AssertionError("Unexpected initial-condition source rate")

    for rate in config.validation_rates:
        cap = int(math.floor(30.0 / float(rate)))
        invalid = [day for day in _sorted_days(bundle.validation_field.get(float(rate))) if int(day) > cap]
        if invalid:
            raise AssertionError(f"Validation horizon violation rate={rate:g}: days={invalid}")
        selected, weights, _ = validation_days_and_weights(src, config, bundle, float(rate))
        if not selected or len(selected) != len(weights):
            raise AssertionError(f"Invalid validation selection rate={rate:g}")
        if config.direction == "drawdown" and len(selected) != len(VALIDATION_PROGRESS_FRACTIONS):
            raise AssertionError(f"Drawdown validation must resolve three distinct days; rate={rate:g}, days={selected}")

    for rate in config.prediction_rates:
        common_cap = int(math.floor(30.0 / float(rate)))
        for cache_name, cache in (("pressure", bundle.prediction_field), ("phreatic", bundle.prediction_phreatic)):
            days = _sorted_days(cache.get(float(rate)))
            invalid = [day for day in days if day > common_cap and not (
                abs(float(rate) - 4.5) <= 1e-9 and int(day) == 7
            )]
            if invalid:
                raise AssertionError(f"Prediction horizon violation {cache_name}, rate={rate:g}: days={invalid}")
    for cache_name, cache in (("pressure", bundle.prediction_field), ("phreatic", bundle.prediction_phreatic)):
        if 7 not in _sorted_days(cache.get(4.5)):
            raise AssertionError(f"Missing designated 4.5 m/d Day7 amplitude {cache_name} truth")

    return build_comparison_protocol(src, config, bundle, evaluation_seed=evaluation_seed)


def write_comparison_protocol(output_dir: Path, protocol: dict[str, Any]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "comparison_protocol.json").open("w", encoding="utf-8") as stream:
        json.dump(protocol, stream, ensure_ascii=False, indent=2)
    cases = protocol["prediction_evaluation"]["cases"]
    pd.DataFrame(cases).to_csv(output_dir / "evaluation_cases.csv", index=False, encoding="utf-8-sig")
    rows = []
    for rate, info in protocol["validation"]["rates"].items():
        for day, weight in zip(info["selected_days"], info["weights"]):
            rows.append({
                "direction": protocol["direction"], "rate_m_per_d": float(rate),
                "day": int(day), "weight": float(weight), "rule": info["rule"],
            })
    pd.DataFrame(rows).to_csv(output_dir / "validation_cases.csv", index=False, encoding="utf-8-sig")


def _make_mlp(width: int, depth: int) -> nn.Sequential:
    layers: list[nn.Module] = [nn.Linear(4, width), nn.Tanh()]
    for _ in range(max(0, depth - 2)):
        layers.extend((nn.Linear(width, width), nn.Tanh()))
    layers.append(nn.Linear(width, 1))
    net = nn.Sequential(*layers)
    for module in net.modules():
        if isinstance(module, nn.Linear):
            nn.init.xavier_normal_(module.weight)
            nn.init.zeros_(module.bias)
    return net


class DirectHeadNet(nn.Module):
    """Unconstrained direct complete-pressure-head predictor for one subdomain."""

    def __init__(self, src, direction: str, width: int = 64, depth: int = 6):
        super().__init__()
        self.src = src
        self.direction = direction
        self.net = _make_mlp(width, depth)

    def normalized_inputs(self, x, z, t, v):
        xs = 2.0 * x / float(self.src.DOMAIN_L) - 1.0
        zs = 2.0 * (z - float(self.src.Z0_BED)) / (float(self.src.Z_TOP - self.src.Z0_BED)) - 1.0
        t_end = 30.0 / (torch.abs(v) + 1e-12)
        progress = t / t_end
        # Do not clamp: the 4.5 m/d Day-7 case must remain a true amplitude extrapolation.
        ts = 2.0 * progress - 1.0
        vs = 2.0 * (v - float(self.src.V_MIN)) / float(self.src.V_MAX - self.src.V_MIN) - 1.0
        return torch.cat((xs, zs, ts, vs), dim=1)

    def forward(self, x, z, t, v):
        raw = self.net(self.normalized_inputs(x, z, t, v))
        return float(self.src.CLAMP_BC) * torch.tanh(raw)


class SpatialXPINN(nn.Module):
    def __init__(self, src, direction: str, interfaces=(100.0, 200.0, 300.0), width=64, depth=6):
        super().__init__()
        self.interfaces = tuple(float(value) for value in interfaces)
        self.networks = nn.ModuleList(
            [DirectHeadNet(src, direction, width=width, depth=depth) for _ in range(len(self.interfaces) + 1)]
        )

    def forward(self, x, z, t, v):
        result = self.networks[-1](x, z, t, v)
        for index in range(len(self.networks) - 2, -1, -1):
            interface = self.interfaces[index]
            left = self.networks[index](x, z, t, v)
            result = torch.where(x < interface, left, result)
            on_interface = torch.isclose(
                x, torch.as_tensor(interface, device=x.device, dtype=x.dtype),
                rtol=0.0, atol=INTERFACE_ROUTE_ATOL,
            )
            right = self.networks[index + 1](x, z, t, v)
            result = torch.where(on_interface, 0.5 * (left + right), result)
        return result


class TemporalXPINN(nn.Module):
    def __init__(self, src, direction: str, windows=(0.0, 0.25, 0.5, 0.75, 1.0), width=64, depth=6):
        super().__init__()
        self.windows = tuple(float(value) for value in windows)
        self.networks = nn.ModuleList(
            [DirectHeadNet(src, direction, width=width, depth=depth) for _ in range(len(self.windows) - 1)]
        )

    def progress(self, t, v):
        return torch.abs(v) * t / 30.0

    def forward(self, x, z, t, v):
        s = self.progress(t, v)
        result = self.networks[-1](x, z, t, v)  # routes s>1 to last net for true extrapolation
        for index in range(len(self.networks) - 2, -1, -1):
            interface = self.windows[index + 1]
            earlier = self.networks[index](x, z, t, v)
            result = torch.where(s < interface, earlier, result)
            on_interface = torch.isclose(
                s, torch.as_tensor(interface, device=s.device, dtype=s.dtype),
                rtol=0.0, atol=INTERFACE_ROUTE_ATOL,
            )
            later = self.networks[index + 1](x, z, t, v)
            result = torch.where(on_interface, 0.5 * (earlier + later), result)
        return result


def parameter_count(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())


def _sample_points(src, n: int, *, s_range=(0.0, 1.0),
                   x_range: tuple[float, float] | None = None, boundary: str | None = None):
    """Sample the physically valid parametric domain using progress s=|v|t/30."""
    n = int(n)
    v = float(src.V_MIN) + torch.rand(n, 1, device=src.device) * float(src.V_MAX - src.V_MIN)
    s_lo, s_hi = map(float, s_range)
    s = s_lo + torch.rand(n, 1, device=src.device) * max(s_hi - s_lo, 1e-8)
    t = s * 30.0 / (torch.abs(v) + 1e-12)
    if boundary == "left":
        x = torch.zeros(n, 1, device=src.device)
    elif boundary == "right":
        x = torch.full((n, 1), float(src.DOMAIN_L), device=src.device)
    else:
        x_lo, x_hi = x_range or (0.0, float(src.DOMAIN_L))
        x = float(x_lo) + torch.rand(n, 1, device=src.device) * float(x_hi - x_lo)
    bed = src.z_bed(x)
    if boundary == "top":
        z = src.z_top(x)
    elif boundary == "bed":
        z = bed
    else:
        z = bed + torch.rand_like(x) * (src.z_top(x) - bed)
    return x, z, t, v


def _scaled_residual_loss(src, model, x, z, t, v):
    x = x.detach().requires_grad_(True)
    z = z.detach().requires_grad_(True)
    t = t.detach().requires_grad_(True)
    v = v.detach().requires_grad_(True)
    residual = src.pde_residual(model, x, z, t, v)
    residual = residual[0] if isinstance(residual, (tuple, list)) else residual
    scaled = residual * float(getattr(src, "PDE_SCALE", 400.0))
    return torch.mean(src.huber_per_elem(scaled, delta=1.0))


def _xpinn_pde_loss(model, src, kind: str, n_total: int):
    losses = []
    networks = list(model.networks)
    counts = [int(n_total) // len(networks)] * len(networks)
    for index in range(int(n_total) % len(networks)):
        counts[index] += 1
    if kind == "spatial":
        bounds = (0.0, *model.interfaces, float(src.DOMAIN_L))
        for index, network in enumerate(networks):
            x, z, t, v = _sample_points(src, counts[index], x_range=(bounds[index], bounds[index + 1]))
            losses.append(_scaled_residual_loss(src, network, x, z, t, v))
    elif kind == "temporal":
        for index, network in enumerate(networks):
            x, z, t, v = _sample_points(
                src, counts[index], s_range=(model.windows[index], model.windows[index + 1])
            )
            losses.append(_scaled_residual_loss(src, network, x, z, t, v))
    else:
        raise ValueError(kind)
    return torch.stack(losses).mean()


def _sample_initial_loss(model, src, bundle: DataBundle, n=2048):
    """Use one sparse Day-0 pressure snapshot as ordinary rate-independent data."""
    arrays = [np.asarray(bundle.initial_field[index], dtype=np.float32).reshape(-1) for index in range(3)]
    count = int(arrays[0].size)
    if count == 0:
        raise AssertionError("The deduplicated Day-0 pressure snapshot is empty")
    sample_count = count if int(n) < 0 else int(n)
    indices = np.random.choice(count, size=sample_count, replace=sample_count > count)
    x = torch.as_tensor(arrays[0][indices], device=src.device).reshape(-1, 1)
    z = torch.as_tensor(arrays[1][indices], device=src.device).reshape(-1, 1)
    target = torch.as_tensor(arrays[2][indices], device=src.device).reshape(-1, 1)
    v = float(src.V_MIN) + torch.rand(sample_count, 1, device=src.device) * float(src.V_MAX - src.V_MIN)
    t = torch.zeros_like(x)
    return F.smooth_l1_loss(model(x, z, t, v), target)


def _boundary_losses(model, src, direction: str, n_bc: int, schedule: dict[str, float | int]):
    x, _, t, v = _sample_points(src, n_bc, boundary="left")
    h = src.Hres_of_t_v(t, v)
    bed = src.z_bed(x)
    top_z = src.z_top(x)
    submerged_top = torch.maximum(bed, torch.minimum(h, top_z))
    z_sub = bed + torch.rand_like(x) * torch.clamp(submerged_top - bed, min=1e-8)
    left = F.smooth_l1_loss(model(x, z_sub, t, v), h - z_sub)

    common = {
        "end_ratio": float(schedule["end_ratio"]),
        "bias_power": float(schedule["bias_power"]),
        "w_power": float(schedule["end_weight_power"]),
    }
    if direction == "rise":
        dry_primary, dry_secondary = src.loss_upstream_dry_zone_bc(
            model, n_bc, 0.0, float(schedule["t_cap"]), **common
        )
        exposed = dry_primary + dry_secondary
    else:
        exposed = src.loss_left_seepage_face(
            model, n_bc, 0.0, float(schedule["t_cap"]), **common
        )

    x_r, z_r, t_r, v_r = _sample_points(src, n_bc, boundary="right")
    right = F.smooth_l1_loss(model(x_r, z_r, t_r, v_r), float(src.H2) - z_r)

    x_t, z_t, t_t, v_t = _sample_points(src, n_bc, boundary="top")
    z_t = z_t.detach().requires_grad_(True)
    psi_t = model(x_t, z_t, t_t, v_t)
    psi_z = torch.autograd.grad(psi_t.sum(), z_t, create_graph=True)[0]
    top = torch.mean((psi_z + 1.0) ** 2)

    x_b, z_b, t_b, v_b = _sample_points(src, n_bc, boundary="bed")
    x_b = x_b.detach().requires_grad_(True)
    z_b = z_b.detach().requires_grad_(True)
    psi_b = model(x_b, z_b, t_b, v_b)
    qn = src.bed_outward_flux_qn(psi_b, x_b, z_b, src.bed_dzdx_fn)
    bed_loss = torch.mean((qn / (float(src.VG["Ks"]) + 1e-12)) ** 2)
    return left, exposed, right, top, bed_loss


def _spatial_interface_loss(model: SpatialXPINN, src, n_per_interface: int = 512):
    solution_losses, residual_losses, flux_losses = [], [], []
    for index, interface in enumerate(model.interfaces):
        x, z, t, v = _sample_points(src, n_per_interface, x_range=(interface, interface + 1e-8))
        x = torch.full_like(x, float(interface)).detach().requires_grad_(True)
        z = z.detach().requires_grad_(True)
        t = t.detach().requires_grad_(True)
        v = v.detach().requires_grad_(True)
        left = model.networks[index](x, z, t, v)
        right = model.networks[index + 1](x, z, t, v)
        solution_losses.append(F.smooth_l1_loss(left, right))
        left_x = torch.autograd.grad(left.sum(), x, create_graph=True, retain_graph=True)[0]
        right_x = torch.autograd.grad(right.sum(), x, create_graph=True, retain_graph=True)[0]
        q_left = -src.K_from_table(left) * left_x
        q_right = -src.K_from_table(right) * right_x
        flux_losses.append(torch.mean(((q_left - q_right) / (float(src.VG["Ks"]) + 1e-12)) ** 2))
        r_left = src.pde_residual(model.networks[index], x, z, t, v)
        r_right = src.pde_residual(model.networks[index + 1], x, z, t, v)
        r_left = r_left[0] if isinstance(r_left, (tuple, list)) else r_left
        r_right = r_right[0] if isinstance(r_right, (tuple, list)) else r_right
        residual_losses.append(F.smooth_l1_loss(
            r_left * float(src.PDE_SCALE), r_right * float(src.PDE_SCALE)
        ))
    return tuple(torch.stack(values).mean() for values in (solution_losses, residual_losses, flux_losses))


def _temporal_interface_loss(model: TemporalXPINN, src, n_per_interface: int = 512):
    solution_losses, residual_losses = [], []
    for index, interface in enumerate(model.windows[1:-1]):
        x, z, _, v = _sample_points(src, n_per_interface)
        t = torch.full_like(v, float(interface)) * 30.0 / (torch.abs(v) + 1e-12)
        x = x.detach().requires_grad_(True)
        z = z.detach().requires_grad_(True)
        t = t.detach().requires_grad_(True)
        v = v.detach().requires_grad_(True)
        earlier = model.networks[index](x, z, t, v)
        later = model.networks[index + 1](x, z, t, v)
        solution_losses.append(F.smooth_l1_loss(earlier, later))
        r_earlier = src.pde_residual(model.networks[index], x, z, t, v)
        r_later = src.pde_residual(model.networks[index + 1], x, z, t, v)
        r_earlier = r_earlier[0] if isinstance(r_earlier, (tuple, list)) else r_earlier
        r_later = r_later[0] if isinstance(r_later, (tuple, list)) else r_later
        residual_losses.append(F.smooth_l1_loss(
            r_earlier * float(src.PDE_SCALE), r_later * float(src.PDE_SCALE)
        ))
    return torch.stack(solution_losses).mean(), torch.stack(residual_losses).mean()


def _jump_summary(values: list[torch.Tensor]) -> dict[str, float]:
    merged = torch.cat([value.detach().abs().reshape(-1) for value in values]).cpu()
    return {
        "mean": float(merged.mean()),
        "p95": float(torch.quantile(merged, 0.95)),
        "max": float(merged.max()),
    }


def interface_jump_metrics(model, src, kind: str, n_per_interface: int = 256) -> dict[str, Any]:
    """Audit adjacent raw subnetworks, independently of the symmetric interface router."""
    head_jumps: list[torch.Tensor] = []
    residual_jumps: list[torch.Tensor] = []
    flux_jumps: list[torch.Tensor] = []
    cuda_devices = [torch.cuda.current_device()] if torch.cuda.is_available() else []
    with torch.random.fork_rng(devices=cuda_devices):
        torch.manual_seed(DEFAULT_EVALUATION_SEED + (0 if kind == "spatial" else 100_003))
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(DEFAULT_EVALUATION_SEED + (0 if kind == "spatial" else 100_003))
        interfaces = model.interfaces if kind == "spatial" else model.windows[1:-1]
        for index, interface in enumerate(interfaces):
            if kind == "spatial":
                x, z, t, v = _sample_points(src, n_per_interface, x_range=(interface, interface + 1e-8))
                x = torch.full_like(x, float(interface))
            else:
                x, z, _, v = _sample_points(src, n_per_interface)
                t = torch.full_like(v, float(interface)) * 30.0 / (torch.abs(v) + 1e-12)
            x = x.detach().requires_grad_(True)
            z = z.detach().requires_grad_(True)
            t = t.detach().requires_grad_(True)
            v = v.detach().requires_grad_(True)
            earlier = model.networks[index](x, z, t, v)
            later = model.networks[index + 1](x, z, t, v)
            head_jumps.append(earlier - later)
            r_earlier = src.pde_residual(model.networks[index], x, z, t, v)
            r_later = src.pde_residual(model.networks[index + 1], x, z, t, v)
            r_earlier = r_earlier[0] if isinstance(r_earlier, (tuple, list)) else r_earlier
            r_later = r_later[0] if isinstance(r_later, (tuple, list)) else r_later
            residual_jumps.append((r_earlier - r_later) * float(src.PDE_SCALE))
            if kind == "spatial":
                earlier_x = torch.autograd.grad(earlier.sum(), x, retain_graph=True)[0]
                later_x = torch.autograd.grad(later.sum(), x, retain_graph=True)[0]
                q_earlier = -src.K_from_table(earlier) * earlier_x
                q_later = -src.K_from_table(later) * later_x
                flux_jumps.append((q_earlier - q_later) / (float(src.VG["Ks"]) + 1e-12))
    metrics: dict[str, Any] = {
        "head_m": _jump_summary(head_jumps),
        "scaled_residual": _jump_summary(residual_jumps),
    }
    if flux_jumps:
        metrics["normalized_darcy_flux"] = _jump_summary(flux_jumps)
    metrics["acceptance_passed"] = bool(
        metrics["head_m"]["mean"] <= INTERFACE_HEAD_MEAN_TOL_M
        and metrics["head_m"]["max"] <= INTERFACE_HEAD_MAX_TOL_M
    )
    return metrics


def _training_schedule(epoch: int, direction: str) -> dict[str, float | int]:
    """Direction-matched HIC curriculum shared by both XPINN baselines."""
    direction = str(direction).lower().strip()
    if direction not in {"rise", "drawdown"}:
        raise ValueError("direction must be 'rise' or 'drawdown'")
    progress = float(np.clip(
        float(epoch) / max(float(TIME_CURRICULUM_RAMP_EPOCHS), 1.0), 0.0, 1.0
    ))
    t_cap = float(TIME_CURRICULUM_START_DAY) + progress * (
        30.0 - float(TIME_CURRICULUM_START_DAY)
    )
    day_cap = int(min(30.0, math.floor(t_cap) + 1))
    epoch_f = float(epoch)
    if int(epoch) <= int(DATA_DELAY_EPOCHS):
        base_data_factor = 0.0
    else:
        base_data_factor = float(np.clip(
            (epoch_f - float(DATA_DELAY_EPOCHS)) / max(float(DATA_RAMP_EPOCHS), 1.0),
            0.0, 1.0,
        ))
    if direction == "rise":
        if int(epoch) < int(TIME_CURRICULUM_RAMP_EPOCHS):
            data_factor = min(base_data_factor, RISE_DATA_FAC_PRE_FULL_CAP)
        else:
            post_progress = float(np.clip(
                (epoch_f - float(TIME_CURRICULUM_RAMP_EPOCHS))
                / max(float(DATA_RAMP_EPOCHS), 1.0),
                0.0, 1.0,
            ))
            post_full_factor = RISE_DATA_FAC_PRE_FULL_CAP + (
                1.0 - RISE_DATA_FAC_PRE_FULL_CAP
            ) * post_progress
            data_factor = float(np.clip(
                max(base_data_factor if base_data_factor < RISE_DATA_FAC_PRE_FULL_CAP else 0.0,
                    post_full_factor),
                0.0, 1.0,
            ))
    else:
        data_factor = base_data_factor

    if int(epoch) <= int(EXPOSED_DELAY_EPOCHS):
        exposed_factor = EXPOSED_MIN_FACTOR
    else:
        exposed_progress = float(np.clip(
            (epoch_f - float(EXPOSED_DELAY_EPOCHS)) / max(float(EXPOSED_RAMP_EPOCHS), 1.0),
            0.0, 1.0,
        ))
        exposed_factor = EXPOSED_MIN_FACTOR + (1.0 - EXPOSED_MIN_FACTOR) * exposed_progress
    return {
        "progress": progress,
        "t_cap": t_cap,
        "day_cap": day_cap,
        "data_factor": data_factor,
        "exposed_factor": exposed_factor,
        "rise_hard_ratio": 0.40 * progress,
        "end_ratio": 0.35 * progress,
        "bias_power": 2.0 + (1.0 - 2.0) * progress,
        "end_weight_power": 2.0 * progress,
    }


def _rise_field_kwargs(hard_idx, hard_ratio: float) -> dict[str, Any]:
    """Final rise-HIC supervised sampler, shared unchanged by both XPINNs."""
    return {
        "huber_delta": 1.0,
        "psi_band": 2.0,
        "front_ratio": 0.5,
        "sat_ratio": 0.25,
        "left_x_max": 80.0,
        "left_front_ratio": 0.25,
        "left_strip_ratio": 0.20,
        "wl_ratio": 0.20,
        "wl_z_band": 18.0,
        "wl_x_max": 60.0,
        "wl_only_unsat": False,
        "left_boundary_x_tol": 8.0,
        "left_boundary_unsat_ratio": 0.20,
        "left_boundary_z_band": 35.0,
        "left_boundary_only_above_water": True,
        "left_boundary_only_unsat": True,
        "dry_ratio": 0.35,
        "dry_x_max": 60.0,
        "dry_z_above_min": 4.0,
        "dry_z_above_max": 28.0,
        "dry_only_unsat": True,
        "hard_idx": hard_idx,
        "hard_ratio": float(hard_ratio),
        "return_details": True,
    }


def _data_loss(model, src, config: DirectionConfig, bundle: DataBundle, *,
               max_day: int, rise_hard_ratio: float = 0.0,
               field_hard_pool: dict[tuple[float, int], np.ndarray] | None = None,
               s_range=(0.0, 1.0)):
    s_lo, s_hi = s_range
    field_hard_pool = field_hard_pool if field_hard_pool is not None else {}
    field_terms = []
    rate_pool = list(config.train_rates)
    np.random.shuffle(rate_pool)
    rates = rate_pool[:min(config.field_rates_per_epoch, len(rate_pool))]
    for rate in rates:
        signed_rate = rate if config.direction == "rise" else -rate
        days = [
            day for day in bundle.train_field.get(rate, {})
            if int(day) <= int(max_day) and s_lo - 1e-9 <= rate * day / 30.0 <= s_hi + 1e-9
        ]
        if not days:
            continue
        day = int(np.random.choice(days, size=1, replace=True)[0])
        if config.direction == "rise":
            key = (float(rate), int(day))
            value = src.loss_data_field_fixed_t(
                model, bundle.train_field[rate], day=day, v_val=float(signed_rate),
                n=int(config.n_field),
                **_rise_field_kwargs(field_hard_pool.get(key), rise_hard_ratio),
            )
            if value is not None and isinstance(value, tuple) and len(value) >= 8:
                loss_value, *_, errors, indices = value
                field_terms.append(loss_value)
                if indices is not None and indices.numel() > 0:
                    idx_np = indices.detach().view(-1).cpu().numpy().astype(int)
                    err_np = errors.detach().abs().view(-1).cpu().numpy()
                    k_add = int(min(128, idx_np.size))
                    if k_add > 0:
                        new_idx = idx_np[np.argsort(err_np)[-k_add:]]
                        old_idx = field_hard_pool.get(key, np.empty((0,), dtype=int))
                        merged = np.unique(np.concatenate((old_idx, new_idx)))
                        field_hard_pool[key] = merged[-1536:]
                continue
        else:
            value = src.loss_data_field_fixed_t(
                model, bundle.train_field[rate], day=day, v_val=float(signed_rate),
                n=int(config.n_field), huber_delta=1.0, psi_band=2.0,
                front_ratio=0.5, sat_ratio=0.25, left_x_max=80.0,
                left_front_ratio=0.35, left_strip_ratio=0.35,
            )
        if value is not None:
            field_terms.append(value[0] if isinstance(value, tuple) else value)

    phreatic_terms = []
    rates = list(np.random.choice(
        list(config.train_rates),
        size=min(config.phreatic_rates_per_epoch, len(config.train_rates)),
        replace=False,
    ))
    for rate in rates:
        rate = float(rate)
        signed_rate = rate if config.direction == "rise" else -rate
        days = [
            day for day in bundle.train_phreatic.get(rate, {})
            if int(day) <= int(max_day) and s_lo - 1e-9 <= rate * day / 30.0 <= s_hi + 1e-9
        ]
        if not days:
            continue
        selected_days = np.random.choice(
            days, size=max(1, int(config.phreatic_days_per_rate)), replace=True
        )
        for day in selected_days:
            value = src.loss_data_phreatic_fixed_t(
                model, bundle.train_phreatic[rate], day=int(day), n=1024,
                v_val=float(signed_rate), left_x_max=30.0, left_ratio=0.60,
                force_front_k=8 if config.direction == "rise" else 0,
            )
            if value is not None:
                phreatic_terms.append(value)
    zero = torch.zeros((), device=src.device)
    return (
        torch.stack(field_terms).mean() if field_terms else zero,
        torch.stack(phreatic_terms).mean() if phreatic_terms else zero,
    )


@torch.no_grad()
def validation_score(model, src, config: DirectionConfig, bundle: DataBundle, *,
                     s_range=(0.0, 1.0), return_details: bool = False,
                     smoke: bool = False):
    """Select by pressure MAE while reporting phreatic MAE on the same validation dates."""
    pressure_by_rate = []
    phreatic_by_rate = []
    details: dict[str, Any] = {}
    for rate in config.validation_rates:
        signed_rate = rate if config.direction == "rise" else -rate
        pressure_values = []
        phreatic_values = []
        selected_days, weights, selection = validation_days_and_weights(
            src, config, bundle, float(rate), s_range=s_range
        )
        pressure_days = []
        pressure_weights = []
        phreatic_days = []
        phreatic_weights = []
        for day, weight in zip(selected_days, weights):
            metrics = src.eval_field_against_cache(
                model, bundle.validation_field[rate], day_index=int(day), v_val=float(signed_rate),
                t_eval=float(day), batch_size=16384,
            )
            if metrics is not None:
                pressure_values.append(float(metrics["mae"]))
                pressure_days.append(int(day))
                pressure_weights.append(float(weight))
            phreatic = src.eval_phreatic_against_cache(
                model, int(day), float(day), src.device,
                bundle.validation_phreatic.get(float(rate), {}),
                v_val=float(signed_rate), n_x=41 if smoke else 201, n_z=81 if smoke else 401,
                anchor_endpoints=False, verbose=False, front_x_max=80.0,
            )
            if phreatic is not None and np.isfinite(float(phreatic["mae"])):
                phreatic_values.append(float(phreatic["mae"]))
                phreatic_days.append(int(day))
                phreatic_weights.append(float(weight))
        rate_details = {**selection}
        if pressure_values:
            pressure_score = float(np.average(pressure_values, weights=pressure_weights))
            pressure_by_rate.append(pressure_score)
            rate_details["pressure"] = {
                "used_days": pressure_days, "used_weights": pressure_weights,
                "day_mae_m": pressure_values, "rate_score_m": pressure_score,
            }
        if phreatic_values:
            phreatic_score = float(np.average(phreatic_values, weights=phreatic_weights))
            phreatic_by_rate.append(phreatic_score)
            rate_details["phreatic"] = {
                "used_days": phreatic_days, "used_weights": phreatic_weights,
                "day_mae_m": phreatic_values, "rate_score_m": phreatic_score,
            }
        details[_rate_key(rate)] = rate_details
    pressure_score = float(np.mean(pressure_by_rate)) if pressure_by_rate else float("inf")
    phreatic_score = float(np.mean(phreatic_by_rate)) if phreatic_by_rate else float("inf")
    score = pressure_score
    details["aggregate"] = {
        "pressure_mae_m": pressure_score,
        "phreatic_mae_m": phreatic_score,
        "checkpoint_score_m": score,
        "checkpoint_formula": "pressure_mae_m",
        "phreatic_line_used_for_selection": False,
    }
    if return_details:
        return score, details
    return score


def _set_lr(optimizer, epoch: int, total_epochs: int):
    if epoch <= int(0.30 * total_epochs):
        lr = 3e-4
    elif epoch <= int(0.60 * total_epochs):
        lr = 1e-4
    else:
        lr = 5e-5
    for group in optimizer.param_groups:
        group["lr"] = lr


def _save_checkpoint(path: Path, model, optimizer, epoch, score, metadata):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state": model.state_dict(), "optimizer_state": optimizer.state_dict(),
            "epoch": int(epoch), "validation_score": float(score), "metadata": metadata,
        }, path,
    )


def _train_xpinn(src, config: DirectionConfig, bundle: DataBundle, output_dir: Path,
                 epochs: int, smoke: bool, kind: str, resume: bool = False):
    if kind == "spatial":
        model = SpatialXPINN(src, config.direction).to(src.device)
        method_name = "XPINN-Spatial"
    elif kind == "temporal":
        model = TemporalXPINN(src, config.direction).to(src.device)
        method_name = "XPINN-Temporal"
    else:
        raise ValueError(kind)

    optimizer = torch.optim.Adam(model.parameters(), lr=3e-4)
    group_count = 9 if kind == "spatial" else 8
    relobralo = src.ReLoBRaLo(group_count, alpha=0.999, rho_prob=0.999, tau=1.0, eps=1e-8,
                              lam_min=0.2, lam_max=5.0, device=src.device, dtype=torch.float32)
    best_score = float("inf")
    best_state = None
    history = []
    interface_history: list[dict[str, Any]] = []
    field_hard_pool: dict[tuple[float, int], np.ndarray] = {}
    start_epoch = 1
    if resume:
        resume_path = output_dir / "latest.pt"
        if not resume_path.exists():
            resume_path = output_dir / "best.pt"
        if resume_path.exists():
            checkpoint = torch.load(resume_path, map_location=src.device, weights_only=False)
            model.load_state_dict(checkpoint["model_state"])
            if "optimizer_state" in checkpoint:
                optimizer.load_state_dict(checkpoint["optimizer_state"])
            start_epoch = int(checkpoint.get("epoch", 0)) + 1
            print(f"[RESUME] {method_name}:{config.direction} from epoch {start_epoch - 1}: {resume_path}")
        best_path = output_dir / "best.pt"
        if best_path.exists():
            best_checkpoint = torch.load(best_path, map_location=src.device, weights_only=False)
            best_epoch = int(best_checkpoint.get("epoch", 0))
            best_schedule = _training_schedule(best_epoch, config.direction)
            time_eligible = bool(
                float(best_schedule["t_cap"]) >= 30.0 * BEST_UPDATE_MIN_TCAP_FRAC - 1e-12
            )
            if time_eligible:
                best_score = float(best_checkpoint.get("validation_score", float("inf")))
                best_state = copy.deepcopy(best_checkpoint["model_state"])
            else:
                print(
                    f"[WARN] Ignoring ineligible prior best.pt at epoch {best_epoch}: "
                    f"time_eligible={time_eligible}"
                )

    start = time.perf_counter()
    eval_every = int(epochs) if smoke else VALIDATION_EVERY
    n_pde = 32 if smoke else config.n_pde
    n_bc = 16 if smoke else config.n_bc
    n_interface = 16 if smoke else 512
    n_ic = 32 if smoke else 2048
    for epoch in range(start_epoch, epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        _set_lr(optimizer, epoch, epochs)
        # Smoke mode exercises the fully active supervised-data branch instead of
        # spending all four integration-test steps inside the formal data-delay phase.
        schedule_epoch = TIME_CURRICULUM_RAMP_EPOCHS if smoke else epoch
        schedule = _training_schedule(schedule_epoch, config.direction)
        pde = _xpinn_pde_loss(model, src, kind, n_pde)
        left, exposed, right, top, bed = _boundary_losses(
            model, src, config.direction, n_bc, schedule
        )
        field, phreatic = _data_loss(
            model, src, config, bundle,
            max_day=int(schedule["day_cap"]),
            rise_hard_ratio=float(schedule["rise_hard_ratio"]),
            field_hard_pool=field_hard_pool,
        )
        ic = _sample_initial_loss(model, src, bundle, n=n_ic)
        if kind == "spatial":
            interface_solution, interface_residual, interface_flux = _spatial_interface_loss(
                model, src, n_per_interface=n_interface
            )
        else:
            interface_solution, interface_residual = _temporal_interface_loss(
                model, src, n_per_interface=n_interface
            )
            interface_flux = torch.zeros((), device=src.device)

        group_terms = [
            pde,
            config.w_left * left + config.w_left * right + config.w_top * top,
            config.w_bed * bed,
            float(schedule["exposed_factor"]) * config.w_exposed * exposed,
            float(schedule["data_factor"]) * (
                config.w_field * field + config.w_phreatic * phreatic
            ),
            config.w_ic * ic,
            config.w_interface_head * interface_solution,
            interface_residual,
        ]
        if kind == "spatial":
            group_terms.append(config.w_interface_flux * interface_flux)
        groups = torch.stack(group_terms)
        weights = relobralo.weights(groups.detach())
        if epoch <= min(3750, max(1, epochs // 8)):
            weights = torch.ones_like(weights)
        loss = torch.sum(weights * groups)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if epoch % eval_every == 0 or epoch == epochs:
            model.eval()
            score, validation_details = validation_score(
                model, src, config, bundle, return_details=True, smoke=smoke
            )
            jump_metrics = interface_jump_metrics(
                model, src, kind, n_per_interface=16 if smoke else 256
            )
            interface_eligible = bool(jump_metrics["acceptance_passed"])
            time_eligible = bool(
                float(schedule["t_cap"]) >= 30.0 * BEST_UPDATE_MIN_TCAP_FRAC - 1e-12
            )
            # Interface jumps are method diagnostics, not a hidden checkpoint gate.
            # The shared validation metric selects the baseline once the time
            # curriculum has reached the predeclared coverage threshold.
            eligible_for_best = bool(smoke or time_eligible)
            aggregate = validation_details.get("aggregate", {})
            row = {
                "epoch": epoch, "loss": float(loss.detach()), "val_checkpoint_score_m": score,
                "val_pressure_mae_m": aggregate.get("pressure_mae_m", float("nan")),
                "val_phreatic_mae_m": aggregate.get("phreatic_mae_m", float("nan")),
                "training_t_cap_day": float(schedule["t_cap"]),
                "training_day_cap": int(schedule["day_cap"]),
                "data_factor": float(schedule["data_factor"]),
                "exposed_factor": float(schedule["exposed_factor"]),
                "soft_ic": float(ic.detach()),
                "interface_solution": float(interface_solution.detach()),
                "interface_residual": float(interface_residual.detach()),
                "interface_flux": float(interface_flux.detach()),
                "interface_head_jump_mean_m": jump_metrics["head_m"]["mean"],
                "interface_head_jump_p95_m": jump_metrics["head_m"]["p95"],
                "interface_head_jump_max_m": jump_metrics["head_m"]["max"],
                "interface_acceptance_passed": bool(jump_metrics["acceptance_passed"]),
                "best_update_time_eligible": time_eligible,
                "eligible_for_best_checkpoint": eligible_for_best,
            }
            history.append(row)
            interface_history.append({"epoch": int(epoch), **jump_metrics})
            print(f"[{method_name}:{config.direction}] {row}")
            metadata = {
                "kind": kind, "method": method_name, "direction": config.direction,
                "comparison_protocol_version": PROTOCOL_VERSION,
                "validation_details": validation_details,
                "interface_jump_metrics": jump_metrics,
                "best_update_time_eligible": time_eligible,
                "eligible_for_best_checkpoint": eligible_for_best,
            }
            _save_checkpoint(output_dir / "latest.pt", model, optimizer, epoch, score, metadata)
            if eligible_for_best and score < best_score:
                best_score = score
                best_state = copy.deepcopy(model.state_dict())
                _save_checkpoint(output_dir / "best.pt", model, optimizer, epoch, score, metadata)

    pd.DataFrame(history).to_csv(output_dir / "training_history.csv", index=False)
    with (output_dir / "interface_diagnostics.json").open("w", encoding="utf-8") as stream:
        json.dump(interface_history, stream, ensure_ascii=False, indent=2)
    if best_state is None and not smoke:
        raise RuntimeError(
            "No checkpoint reached the predeclared time-coverage eligibility rule; "
            "latest.pt and training diagnostics are retained."
        )
    if best_state is not None:
        model.load_state_dict(best_state)
    elapsed = time.perf_counter() - start
    return model, elapsed


def train_spatial(src, config: DirectionConfig, bundle: DataBundle, output_dir: Path, epochs: int,
                  smoke: bool, resume: bool = False):
    return _train_xpinn(src, config, bundle, output_dir, epochs, smoke, "spatial", resume=resume)


def train_temporal(src, config: DirectionConfig, bundle: DataBundle, output_dir: Path, epochs: int,
                   smoke: bool, resume: bool = False):
    return _train_xpinn(src, config, bundle, output_dir, epochs, smoke, "temporal", resume=resume)


def _case_evaluation_seed(base_seed: int, direction: str, rate: float, day: int) -> int:
    direction_offset = 0 if direction == "rise" else 1_000_003
    seed = int(base_seed) + direction_offset + int(round(float(rate) * 1000.0)) * 1009 + int(day) * 9176
    return seed % (2**31 - 1)


def _write_prediction_summaries(rows: list[dict[str, Any]], output_dir: Path) -> None:
    frame = pd.DataFrame(rows)
    if frame.empty:
        return
    metric_columns = [
        name for name in ("pressure_mae", "pressure_rmse", "phreatic_mae", "phreatic_rmse")
        if name in frame.columns
    ]
    # Common-range summaries exclude the known initial state and keep the
    # designated 4.5 m/d Day7 amplitude extrapolation separate.
    amplitude_mask = ((frame["rate_m_per_d"] - 4.5).abs() <= 1e-9) & (frame["day"] == 7)
    common = frame[(frame["day"] > 0) & ~amplitude_mask].copy()
    if not common.empty:
        by_rate = common.groupby(["direction", "rate_m_per_d"], as_index=False).agg(
            n_days=("day", "nunique"),
            **{name: (name, "mean") for name in metric_columns},
        )
        by_rate.to_csv(output_dir / "prediction_summary_by_rate.csv", index=False, encoding="utf-8-sig")
        equal_rate = {
            "direction": str(by_rate["direction"].iloc[0]),
            "n_rates": int(by_rate["rate_m_per_d"].nunique()),
            **{name: float(by_rate[name].mean()) for name in metric_columns},
        }
        pd.DataFrame([equal_rate]).to_csv(
            output_dir / "prediction_summary_equal_rate.csv", index=False, encoding="utf-8-sig"
        )
    amplitude = frame[amplitude_mask].copy()
    if not amplitude.empty:
        amplitude.to_csv(output_dir / "amplitude_extrapolation_day7.csv", index=False, encoding="utf-8-sig")


def evaluate_prediction_sets(model, src, config: DirectionConfig, bundle: DataBundle, output_dir: Path,
                             smoke: bool = False, evaluation_seed: int = DEFAULT_EVALUATION_SEED):
    rows = []
    model.eval()
    pred_dirs = _scan_rate_directories(config.prediction_field_root)
    amp_dirs = _scan_rate_directories(config.amplitude_field_root)

    def day_files(rate: float) -> dict[int, Path]:
        """Use normal files except for the designated 4.5 m/d Day7 amplitude case."""
        files: dict[int, Path] = {}
        for root, is_amplitude in ((pred_dirs.get(rate), False), (amp_dirs.get(rate), True)):
            if root is None:
                continue
            for path in root.glob("*.xlsx"):
                match = re.search(r"day\s*([0-9]+)", path.stem, flags=re.IGNORECASE)
                if match:
                    day = int(match.group(1))
                    if is_amplitude and abs(rate - 4.5) <= 1e-6 and day == 7:
                        files[day] = path
                    else:
                        files.setdefault(day, path)
        return files

    for rate in config.prediction_rates:
        if smoke and rate != config.prediction_rates[0]:
            continue
        signed_rate = rate if config.direction == "rise" else -rate
        field_cache = bundle.prediction_field.get(rate, {})
        ph_cache = bundle.prediction_phreatic.get(rate, {})
        source_files = day_files(rate)
        eval_days = sorted(field_cache)
        if smoke and eval_days:
            eval_days = [eval_days[-1]]
        direction_zh = "上升" if config.direction == "rise" else "下降"
        rate_token = f"{rate:g}"
        case_dir = output_dir / f"库水位{direction_zh}{rate_token}md预测情况"
        pressure_dir = case_dir / "压力水头预测"
        phreatic_dir = case_dir / "浸润线预测"
        figure_dir = case_dir / "figures"
        metrics_dir = case_dir / "metrics"
        for path in (pressure_dir, phreatic_dir, figure_dir, metrics_dir):
            path.mkdir(parents=True, exist_ok=True)
        pressure_rows = []
        phreatic_rows = []

        for day in eval_days:
            field = src.eval_field_against_cache(
                model, field_cache, day_index=int(day), v_val=float(signed_rate), t_eval=float(day), batch_size=16384
            )
            ph = None
            if day in ph_cache:
                ph = src.eval_phreatic_against_cache(
                    model, day_index=int(day), t_eval=float(day), device_unused=None,
                    ph_cache=ph_cache, v_val=float(signed_rate), n_x=401, n_z=801,
                    method="scan", front_x_max=80.0,
                )
            case_seed = _case_evaluation_seed(evaluation_seed, config.direction, rate, int(day))
            seed_everything(case_seed)
            physics = physical_consistency_metrics(
                model, src, config, t_value=float(day), v_value=float(signed_rate),
                n_domain=64 if smoke else 4096, n_boundary=32 if smoke else 1024,
            )
            rows.append({
                "direction": config.direction, "rate_m_per_d": rate, "day": int(day),
                "progress": rate * float(day) / 30.0,
                "evaluation_seed": case_seed,
                "pressure_mae": None if field is None else field.get("mae"),
                "pressure_rmse": None if field is None else field.get("rmse"),
                "phreatic_mae": None if ph is None else ph.get("mae"),
                "phreatic_rmse": None if ph is None else ph.get("rmse"),
                **physics,
            })

            input_xlsx = source_files.get(int(day))
            if input_xlsx is not None:
                pressure_metric = src.append_pinn_prediction_to_pressure_head_excel(
                    model, in_xlsx=str(input_xlsx),
                    out_xlsx=str(pressure_dir / f"Day{int(day)}_with_pred.xlsx"),
                    day=int(day), v_val=float(signed_rate), batch_size=16384,
                )
                if pressure_metric is not None:
                    pressure_rows.append(pressure_metric)

            x_ref = np.linspace(0.0, float(src.DOMAIN_L), 401)
            src.export_predicted_phreatic_to_excel(
                model, day=int(day), v_val=float(signed_rate), x_ref=x_ref,
                out_path=str(phreatic_dir / f"PRED_phreatic_Day{int(day)}.xlsx"),
                method="scan", nx_pred=401, nz_pred=801, smooth_k=9,
            )
            if day in ph_cache:
                comparison = src.export_phreatic_pred_vs_true_to_excel(
                    model, ph_cache, day=int(day), v_val=float(signed_rate),
                    out_xlsx=str(phreatic_dir / f"Phreatic_Day{int(day)}_pred_vs_true.xlsx"),
                    n_x=401, n_z=801, method="scan",
                )
                if ph is not None:
                    phreatic_rows.append({"day": int(day), **ph})

            src.plot_cloud_and_phreatic(
                model, t_val=float(day), v_val=float(signed_rate), nx=240, nz=120,
                method="scan", true_line=ph_cache.get(day),
                save_path=str(figure_dir / f"Day{int(day)}_psi_phreatic.png"),
                show=False, dpi=200,
            )

        if pressure_rows:
            pd.DataFrame(pressure_rows).to_csv(
                metrics_dir / f"pressure_metrics_{config.direction}_v{rate_token}.csv",
                index=False, encoding="utf-8-sig",
            )
        if phreatic_rows:
            pd.DataFrame(phreatic_rows).to_csv(
                metrics_dir / f"phreatic_metrics_{config.direction}_v{rate_token}.csv",
                index=False, encoding="utf-8-sig",
            )
    output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output_dir / "prediction_metrics.csv", index=False)
    _write_prediction_summaries(rows, output_dir)
    return rows


def _domain_points(src, n: int, t_value: float, v_value: float, *, x_max: float | None = None):
    xmax = float(src.DOMAIN_L if x_max is None else x_max)
    x = torch.rand(int(n), 1, device=src.device) * xmax
    z0 = src.z_bed(x)
    z = z0 + torch.rand_like(x) * (float(src.Z_TOP) - z0)
    t = torch.full_like(x, float(t_value))
    v = torch.full_like(x, float(v_value))
    return src.make_leaf4(x, z, t, v, require_grad_v=False)


def _mass_balance_integral(model, src, t_value: float, v_value: float, n_int: int, n_bnd: int):
    """Integral storage/flux closure; same definition as the submitted drawdown code."""
    grad = torch.autograd.grad
    L, z0, ztop, slope = map(float, (src.DOMAIN_L, src.Z0_BED, src.Z_TOP, src.tan_theta))
    x, z, t, v = _domain_points(src, n_int, t_value, v_value)
    h = ztop - src.z_bed(x)
    psi = model(x, z, t, v)
    psi_t = grad(psi.sum(), t, create_graph=False)[0]
    storage = L * torch.mean(h * src.vg_storage_M(psi) * psi_t)

    z_l = torch.linspace(z0, ztop, int(n_bnd), device=src.device).view(-1, 1)
    x_l = torch.zeros_like(z_l)
    x_l, z_l, t_l, v_l = src.make_leaf4(x_l, z_l, torch.full_like(x_l, t_value),
                                         torch.full_like(x_l, v_value), require_grad_v=False)
    psi_l = model(x_l, z_l, t_l, v_l)
    q_left = (ztop - z0) * torch.mean(src.K_from_table(psi_l) * grad(psi_l.sum(), x_l)[0])

    x_r = torch.full((int(n_bnd), 1), L, device=src.device)
    z_r = torch.linspace(float(src.z_bed(x_r[:1]).item()), ztop, int(n_bnd), device=src.device).view(-1, 1)
    x_r, z_r, t_r, v_r = src.make_leaf4(x_r, z_r, torch.full_like(x_r, t_value),
                                         torch.full_like(x_r, v_value), require_grad_v=False)
    psi_r = model(x_r, z_r, t_r, v_r)
    q_right = (ztop - float(src.z_bed(x_r[:1]).item())) * torch.mean(
        -src.K_from_table(psi_r) * grad(psi_r.sum(), x_r)[0])

    x_t = torch.rand(int(n_bnd), 1, device=src.device) * L
    z_t = torch.full_like(x_t, ztop)
    x_t, z_t, t_t, v_t = src.make_leaf4(x_t, z_t, torch.full_like(x_t, t_value),
                                         torch.full_like(x_t, v_value), require_grad_v=False)
    psi_tn = model(x_t, z_t, t_t, v_t)
    q_top = L * torch.mean(-src.K_from_table(psi_tn) * (grad(psi_tn.sum(), z_t)[0] + 1.0))

    x_b = torch.rand(int(n_bnd), 1, device=src.device) * L
    z_b = src.z_bed(x_b)
    x_b, z_b, t_b, v_b = src.make_leaf4(x_b, z_b, torch.full_like(x_b, t_value),
                                         torch.full_like(x_b, v_value), require_grad_v=False)
    psi_b = model(x_b, z_b, t_b, v_b)
    psi_bx, psi_bz = grad(psi_b.sum(), (x_b, z_b))
    kb = src.K_from_table(psi_b)
    q_bed = L * torch.mean(slope * (-kb * psi_bx) - (-kb * (psi_bz + 1.0)))

    terms = (storage, q_left, q_right, q_top, q_bed)
    imbalance = torch.abs(sum(terms)) / (sum(torch.abs(q) for q in terms) + 1e-12)
    return {"storage_integral": float(storage.detach()), "left_flux_integral": float(q_left.detach()),
            "right_flux_integral": float(q_right.detach()), "top_flux_integral": float(q_top.detach()),
            "bed_flux_integral": float(q_bed.detach()), "mass_balance_relative": float(imbalance.detach())}


def physical_consistency_metrics(model, src, config: DirectionConfig, *, t_value: float, v_value: float,
                                 n_domain: int = 4096, n_boundary: int = 1024):
    """Independent physics diagnostics; none of these values is used to select checkpoints."""
    with torch.enable_grad():
        x, z, t, v = _domain_points(src, n_domain, t_value, v_value)
        residual = src.pde_residual(model, x, z, t, v)
        residual = residual[0] if isinstance(residual, tuple) else residual
        xf, zf, tf, vf = _domain_points(src, max(32, n_domain // 2), t_value, v_value, x_max=20.0)
        front = src.pde_residual(model, xf, zf, tf, vf)
        front = front[0] if isinstance(front, tuple) else front

        h_res = float(src.Hres_of_t_v(torch.tensor([[t_value]], device=src.device),
                                      torch.tensor([[v_value]], device=src.device)).item())
        z_sub = torch.linspace(float(src.Z0_BED), h_res, int(n_boundary), device=src.device).view(-1, 1)
        x_sub = torch.zeros_like(z_sub)
        x_sub, z_sub, t_sub, v_sub = src.make_leaf4(
            x_sub, z_sub, torch.full_like(x_sub, t_value), torch.full_like(x_sub, v_value), require_grad_v=False)
        psi_sub = model(x_sub, z_sub, t_sub, v_sub)

        dry_lo = min(float(src.Z_TOP), h_res)
        z_dry = torch.linspace(dry_lo, float(src.Z_TOP), int(n_boundary), device=src.device).view(-1, 1)
        x_dry = torch.zeros_like(z_dry)
        x_dry, z_dry, t_dry, v_dry = src.make_leaf4(
            x_dry, z_dry, torch.full_like(x_dry, t_value), torch.full_like(x_dry, v_value), require_grad_v=False)
        psi_dry = model(x_dry, z_dry, t_dry, v_dry)
        qn_dry = src.K_from_table(psi_dry) * torch.autograd.grad(psi_dry.sum(), x_dry)[0]

        x_b = torch.rand(int(n_boundary), 1, device=src.device) * float(src.DOMAIN_L)
        z_b = src.z_bed(x_b)
        x_b, z_b, t_b, v_b = src.make_leaf4(
            x_b, z_b, torch.full_like(x_b, t_value), torch.full_like(x_b, v_value), require_grad_v=False)
        psi_b = model(x_b, z_b, t_b, v_b)
        qn_b = src.bed_outward_flux_qn(psi_b, x_b, z_b, src.bed_dzdx_fn)

        metrics = {
            "pde_mae_global": float(residual.abs().mean().detach()),
            "pde_mae_front_x0_20": float(front.abs().mean().detach()),
            "left_submerged_head_mae": float((psi_sub - (h_res - z_sub)).abs().mean().detach()),
            "left_exposed_positive_head_mae": float(F.relu(psi_dry).mean().detach()),
            "left_exposed_reverse_flux_mae": float(F.relu(-qn_dry).mean().detach()),
            "bed_flux_abs_mean": float(qn_b.abs().mean().detach()),
        }
        metrics.update(_mass_balance_integral(model, src, t_value, v_value,
                                              max(32, n_domain // 2), max(16, n_boundary // 2)))
        return metrics


def run(direction: str, kind: str, *, epochs: int | None = None, seed: int = 2025,
        output: str | None = None, smoke: bool = False, skip_evaluation: bool = False,
        resume: bool = False, evaluation_seed: int = DEFAULT_EVALUATION_SEED):
    config = make_direction_config(direction)
    if epochs is None:
        epochs = config.epochs
    if smoke:
        epochs = max(4, min(int(epochs), 4))
        config = DirectionConfig(**{**asdict(config), "n_pde": 32, "n_bc": 16,
                                    "n_field": 16, "field_rates_per_epoch": 1,
                                    "phreatic_rates_per_epoch": 1, "phreatic_days_per_rate": 1})
    src = load_source(config)
    # Frozen source imports set a legacy seed. Reapply the requested run seed so
    # different experiment seeds truly change initialization and sampling.
    seed_everything(seed)
    # Data and model computations must use the same numerical precision as HIC-iPINN.
    torch.set_default_dtype(torch.float32)
    bundle = load_or_build_data_bundle(src, config)
    output_dir = Path(output) if output else HERE / "runs" / f"{kind}_{direction}_seed{seed}"
    output_dir.mkdir(parents=True, exist_ok=True)
    protocol = validate_comparison_protocol(
        src, config, bundle, evaluation_seed=evaluation_seed
    )
    write_comparison_protocol(output_dir, protocol)
    with (output_dir / "run_config.json").open("w", encoding="utf-8") as stream:
        json.dump({**asdict(config), "source_file": str(config.source_file), "kind": kind,
                   "method": "XPINN-Spatial" if kind == "spatial" else "XPINN-Temporal",
                   "seed": seed, "evaluation_seed": evaluation_seed, "epochs": epochs,
                   "comparison_protocol_version": PROTOCOL_VERSION,
                   "validation_protocol": protocol["validation"]},
                  stream, ensure_ascii=False, indent=2, default=str)
    if kind == "spatial":
        model, training_seconds = train_spatial(src, config, bundle, output_dir, int(epochs), smoke, resume=resume)
    elif kind == "temporal":
        model, training_seconds = train_temporal(
            src, config, bundle, output_dir, int(epochs), smoke, resume=resume
        )
    else:
        raise ValueError("kind must be 'spatial' or 'temporal'")
    metadata = {
        "kind": kind, "method": "XPINN-Spatial" if kind == "spatial" else "XPINN-Temporal",
        "direction": direction, "seed": seed, "evaluation_seed": evaluation_seed,
        "parameters": parameter_count(model), "training_seconds": training_seconds,
        "device": str(src.device), "dtype": "float32",
        "comparison_protocol_version": PROTOCOL_VERSION,
        "validation_selected_days": {
            rate: info["selected_days"] for rate, info in protocol["validation"]["rates"].items()
        },
    }
    if not skip_evaluation:
        metadata["prediction_rows"] = len(evaluate_prediction_sets(
            model, src, config, bundle, output_dir, smoke=smoke, evaluation_seed=evaluation_seed
        ))
    with (output_dir / "run_summary.json").open("w", encoding="utf-8") as stream:
        json.dump(metadata, stream, ensure_ascii=False, indent=2)
    print(json.dumps(metadata, ensure_ascii=False, indent=2))
    return model, metadata


def cli(default_direction: str | None = None, default_kind: str | None = None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--direction", choices=("rise", "drawdown"), default=default_direction)
    parser.add_argument("--kind", choices=("spatial", "temporal"), default=default_kind)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--seed", type=int, default=2025)
    parser.add_argument("--evaluation-seed", type=int, default=DEFAULT_EVALUATION_SEED,
                        help="Fixed physical-diagnostic sampling seed shared by all models")
    parser.add_argument("--output", default=None)
    parser.add_argument("--smoke", action="store_true", help="Four-step integration test with reduced batches")
    parser.add_argument("--skip-evaluation", action="store_true")
    parser.add_argument("--resume", action="store_true", help="Resume from latest.pt or best.pt when available")
    args = parser.parse_args()
    if args.direction is None or args.kind is None:
        parser.error("direction and kind are required")
    run(args.direction, args.kind, epochs=args.epochs, seed=args.seed, output=args.output,
        smoke=args.smoke, skip_evaluation=args.skip_evaluation, resume=args.resume,
        evaluation_seed=args.evaluation_seed)


if __name__ == "__main__":
    cli()
