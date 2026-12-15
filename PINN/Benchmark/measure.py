import csv
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from predict import coordinates, load_model


def main():
    _, x, z = coordinates(ROOT / "GeoStudio/mesh/prediction_nodes_6601.csv")
    x, z = x.astype(np.float32), z.astype(np.float32)
    output = ROOT / "outputs" / "measured_inference.csv"
    output.parent.mkdir(exist_ok=True)
    with output.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["direction", "rate_m_d", "repeat", "seconds"])
        for direction in ("rise", "drawdown"):
            model, source = load_model("HIC-iPINN", direction, False, 30)
            for i in range(8, 48):
                records = [{"x": x, "z": z, "day": day} for day in range(1, 300 // i + 1)]
                def run():
                    run_usable_prediction(model, records, i / 10, source.device, 16384, direction)
                for index, elapsed in enumerate(timed_repetitions(run, source.device, 3, 20), 1):
                    writer.writerow([direction, i / 10, index, elapsed])
    print(output)


def sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


@torch.inference_mode()
def run_usable_prediction(model, records: list[dict], rate: float, device: torch.device, batch_size: int, direction: str) -> None:
    signed_rate = float(rate) if direction == "rise" else -float(rate)
    for rec in records:
        n = rec["x"].size
        result = np.empty(n, dtype=np.float32)
        for start in range(0, n, batch_size):
            stop = min(n, start + batch_size)
            x = torch.from_numpy(rec["x"][start:stop]).view(-1, 1).to(device=device)
            z = torch.from_numpy(rec["z"][start:stop]).view(-1, 1).to(device=device)
            t = torch.full_like(x, float(rec["day"]))
            v = torch.full_like(x, signed_rate)
            pred = model(x, z, t, v)
            result[start:stop] = pred.detach().cpu().numpy().reshape(-1)


def timed_repetitions(action, device: torch.device, warmups: int, repetitions: int) -> list[float]:
    for _ in range(warmups):
        action()
    sync(device)
    times: list[float] = []
    for _ in range(repetitions):
        sync(device)
        start = time.perf_counter()
        action()
        sync(device)
        times.append(time.perf_counter() - start)
    return times


if __name__ == "__main__":
    main()
