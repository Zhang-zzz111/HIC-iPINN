from datetime import datetime
from pathlib import Path
import hashlib
import json
import os

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parents[1]
JOURNAL = ROOT / "provenance"
ARCHIVED = ROOT.parent / "Random_seeds"
NATIVE = PROJECT / "GeoStudio/native"
SOLVER = Path(os.environ.get("GEOSTUDIO_GEOCMD", "GeoCmd.exe"))
BASE_KS = 0.58
NEW_KS = 0.696
RATIO = NEW_KS / BASE_KS

RATES = tuple(range(8, 48))
TRAIN = (10, 20, 30)
VALID = (15, 25)
REPRESENTATIVE = (8, 27, 45, 47)
DIRECTIONS = {
    "rise": {
        "cn": "上升", "xml": "rise.xml", "left": 145., "right": 157., "sign": 1,
        "xml_sha": "f909c29c9d88d8c51d09323b8ce7ae85a58ba861672a17bbe1a249808f5ed493",
        "transient": ARCHIVED / "original_sources/rise.py",
        "transient_sha": "0fd4ad5d27d01963e17a3c7ca3fb9b40648f6a410df87144cf65fa4594f61fb5",
        "steady": PROJECT / "PINN/Steady/rise/train.py",
        "frozen_sha": "1b4ea11aff72167ed2338c45286713a83ad711d890359663034a3f454387c6c3",
        "line_grid": (401, 801),
    },
    "drawdown": {
        "cn": "下降", "xml": "fall.xml", "left": 175., "right": 195., "sign": -1,
        "xml_sha": "8d6fb7087dee2aa92dd8cdcf88a381e24d9b96c76687d98ac8bc24830cf41578",
        "transient": ARCHIVED / "original_sources/drawdown.py",
        "transient_sha": "1b503f099f75578e1287eb46ada0ef3a51f5841035e28b1ffa10554bad1dbc6a",
        "steady": PROJECT / "PINN/Steady/drawdown/train.py",
        "frozen_sha": "fc4c31aec5006808c9136e5839782f76aab926b3ff3d3d71cfb1d8cf0ea12c0a",
        "line_grid": (201, 401),
    },
}

def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()

def now():
    return datetime.now().astimezone().isoformat(timespec="seconds")

def save_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    draft = path.with_name(path.name + "." + str(os.getpid()) + ".tmp")
    draft.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf-8")
    os.replace(draft, path)

def case_name(v10):
    return "v" + str(v10 // 10) + "p" + str(v10 % 10)
