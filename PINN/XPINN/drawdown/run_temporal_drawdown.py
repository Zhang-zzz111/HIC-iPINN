
from pathlib import Path as _PaperPath
_PAPER_ROOT = _PaperPath(__file__).resolve().parents[3]

from baseline_core import cli

if __name__ == "__main__":
    cli(default_direction="drawdown", default_kind="temporal")
