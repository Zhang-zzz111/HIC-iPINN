from __future__ import annotations

from pathlib import Path as _PaperPath
_PAPER_ROOT = _PaperPath(__file__).resolve().parents[4]


import importlib.util
import os
from typing import Any, Dict, List


ORIGINAL_NAME = "global_mass_balance_global_minimal.py"
OUTPUT_SUBDIR = "global_mass_balance_check_output_tfracs_rise_4p5day7"
TARGET_RATE = 4.5
TARGET_DAY = 7.0


def _load_original():
    here = os.path.dirname(__file__)
    src = os.path.join(here, ORIGINAL_NAME)
    if not os.path.exists(src):
        raise FileNotFoundError(f"Original script not found: {src}")
    spec = importlib.util.spec_from_file_location("mass_balance_up_rise_src", src)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import original script: {src}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _patch_schedule_builder(mod):
    orig = mod.get_eval_schedule_for_v

    def patched(inner_mod, v_val: float) -> List[Dict[str, Any]]:
        schedule = orig(inner_mod, v_val)
        if abs(abs(float(v_val)) - TARGET_RATE) > 1e-9:
            return schedule

        patched_schedule: List[Dict[str, Any]] = []
        for item in schedule:
            new_item = dict(item)
            if abs(float(new_item.get("frac", -999.0)) - 1.0) <= 1e-9:
                new_item["t_eval"] = float(TARGET_DAY)
                new_item["day_like"] = int(TARGET_DAY)
                new_item["eval_tag"] = f"{new_item.get('eval_tag', 'frac1.00')}_day7"
            patched_schedule.append(new_item)
        patched_schedule = sorted(
            patched_schedule,
            key=lambda d: (float(d["t_eval"]), int(d["eval_index"])),
        )
        return patched_schedule

    mod.get_eval_schedule_for_v = patched


def main():
    mod = _load_original()
    mod.OUT_DIR = os.path.join(os.path.dirname(__file__), OUTPUT_SUBDIR)
    os.makedirs(mod.OUT_DIR, exist_ok=True)
    _patch_schedule_builder(mod)
    mod.main()


if __name__ == "__main__":
    main()
