"""Recompute the openRE profiles and compare them with the archived solutions."""

import numpy as np
import pandas as pd
from pathlib import Path

from Richards import run_RE

ROOT = Path(__file__).resolve().parent
PARAMETERS = dict(thetaR=0.075, thetaS=0.287, alpha=1.611e6, beta=3.96,
                  A=1.175e6, gamma=4.74, Ks=0.00944)


def profile(dz):
    # The openRE column uses centimetres and seconds. The CSV files use metres.
    depth = np.arange(dz, 40.0, dz)
    t = np.arange(361, dtype=float)
    initial = np.full(len(depth), -61.5)
    top = np.full(len(t), -20.7)
    bottom = np.full(len(t), -61.5)
    psi, _, _ = run_RE(1.0, t, dz, 40.0, len(depth), initial, top, bottom, PARAMETERS)
    z = np.r_[0, depth, 40] / 100
    result = pd.DataFrame({"depth_m": z, "elevation_m": 0.4 - z})
    for second in range(60, 361, 60):
        result[f"psi_t{second}s_m"] = np.r_[top[second], psi[second], bottom[second]] / 100
    return result


if __name__ == "__main__":
    for dz in (0.0625, 0.03125):
        name = f"openre_dz{dz / 100:g}m.csv"
        computed = profile(dz)
        computed.to_csv(Path.cwd() / f"recomputed_{name}", index=False)
        archived = pd.read_csv(ROOT / name)
        delta = computed.to_numpy() - archived[computed.columns].to_numpy()
        print(f"{name}: maximum absolute difference {abs(delta).max():.3g} m")
        np.testing.assert_allclose(delta, 0, atol=1e-7, rtol=0)
