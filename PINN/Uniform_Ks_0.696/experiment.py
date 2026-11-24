from datetime import datetime
from pathlib import Path
import hashlib
import json
import os

ROOT = Path(__file__).resolve().parent
PROJECT = Path(os.environ.get("HIC_ORIGINAL_PROJECT", r"G:\Software\Pycharm\Project1"))
JOURNAL = Path(os.environ.get("HIC_ORIGINAL_JOURNAL", r"G:\UBZ\Journal of Hydrology"))
ARCHIVED = PROJECT / "HIC-iPINN_审稿意见14_随机种子试验_20261115" / "试验工程"
NATIVE = PROJECT / "提交版程序" / "预测结果时间" / "GeoStudio批量结果_30m_40工况"
SOLVER = Path(os.environ.get("GEOSTUDIO_GEOCMD",r"G:\Software\GEO-SLOPE\GeoStudio 8\Bin\GeoCmd.exe"))
BASE_KS = 0.58
NEW_KS = 0.696
RATIO = NEW_KS / BASE_KS
# Integers are tenths of a metre per day. Training and validation match the final scripts.
RATES = tuple(range(8, 48))
TRAIN = (10, 20, 30)
VALID = (15, 25)
REPRESENTATIVE = (8, 27, 45, 47)
DIRECTIONS = {
    "rise": {
        "cn": "上升", "xml": "rise.xml", "left": 145., "right": 157., "sign": 1,
        "xml_sha": "f909c29c9d88d8c51d09323b8ce7ae85a58ba861672a17bbe1a249808f5ed493",
        "transient": PROJECT / "最终确定程序包_20260721" / "HIC-iPINN_正式训练程序" / "上升_HIC-iPINN_正式训练.py",
        "transient_sha": "724e761c5a122e1b947e12a85c34032fd56754fd35769217d1af8c3553ad0042",
        "steady": PROJECT / "3.24上升" / "修改VG函数" / "初始浸润场" / "上升初始场代码.py",
        "frozen_sha": "1b4ea11aff72167ed2338c45286713a83ad711d890359663034a3f454387c6c3",
        "line_grid": (401, 801),
    },
    "drawdown": {
        "cn": "下降", "xml": "fall.xml", "left": 175., "right": 195., "sign": -1,
        "xml_sha": "8d6fb7087dee2aa92dd8cdcf88a381e24d9b96c76687d98ac8bc24830cf41578",
        "transient": JOURNAL / "HIC-iPINN_完整互补残差_20261111" / "sources" / "corrected" / "hic.py",
        "transient_sha": "c72d2f1bc0852e2122775ed4de64200f1a6193ad59aae86a94e5557d5db1900e",
        "steady": PROJECT / "4.4下降" / "初始浸润场" / "左边界定水头初始场.py",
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
