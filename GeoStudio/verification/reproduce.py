"""Recalculate the pressure-head errors in Tables D.2 and D.4."""

import csv
from functools import lru_cache
from pathlib import Path
from xml.etree import ElementTree
from zipfile import ZipFile

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent


def nodal_heads(archive, name):
    with archive.open(name) as stream:
        df = pd.read_csv(stream, index_col="Node")
    if not df.index.is_unique or not np.isfinite(df.TotalHead).all():
        raise ValueError(f"Invalid node data in {name}")
    return df.TotalHead


def celia():
    folder = ROOT / "celia"
    ref = pd.read_csv(folder / "openre_dz0.0003125m.csv")
    depth = np.linspace(0, 0.4, 161)
    result = []
    with ZipFile(folder / "seepw.zip") as files:
        for dz, dt in [(0.01, 1), (0.005, 0.5), (0.0025, 0.25)]:
            case = f"seepw_dz{dz:g}_dt{dt:g}s"
            model = ElementTree.fromstring(files.read(f"{case}/model.xml"))
            elevation = pd.Series({int(n.get("ID")): float(n.get("Y"))
                                   for n in model.find("MeshItems/Nodes")})
            step = round(360 / dt)
            h = nodal_heads(files, f"{case}/Celia infiltration/{step:03d}/node.csv")
            y = elevation.loc[h.index]
            profile = (h - y).groupby(y).mean().sort_index(ascending=False)
            seepw = np.interp(depth, 0.4 - profile.index.to_numpy(), profile)
            openre = np.interp(depth, ref.depth_m, ref.psi_t360s_m)
            delta = seepw - openre
            result.append([f"{dz:.4f}", f"{dt:.2f}", "360",
                           f"{np.sqrt(np.mean(delta**2)):.6f}", f"{abs(delta).max():.6f}"])
    return result


def interpolate(grid, count):
    source = np.linspace(0, 1, grid.shape[1])
    target = np.linspace(0, 1, count)
    return np.array([np.interp(target, source, row) for row in grid])


def refinement():
    folder = ROOT / "refinement"
    matrix = pd.read_csv(folder / "run_matrix.csv")
    heads = {}
    with ZipFile(folder / "projects.zip") as projects, ZipFile(folder / "fields.zip") as fields:
        @lru_cache(maxsize=None)
        def node_ids(project):
            mesh = ElementTree.fromstring(projects.read(project)).find("MeshItems")
            active = {int(i) for el in mesh.find("Elements") for i in el.get("Node").split(",")}
            nodes = sorted((float(n.get("X")), float(n.get("Y")), int(n.get("ID")))
                           for n in mesh.find("Nodes") if int(n.get("ID")) in active)
            nx = len({x for x, _, _ in nodes})
            return np.array([i for _, _, i in nodes]).reshape(nx, -1)

        for row in matrix.itertuples():
            ids = node_ids(row.project)
            values = nodal_heads(fields, row.field).loc[ids.ravel()].to_numpy()
            if values.size != row.active_nodes:
                raise ValueError(row.project)
            # Both meshes share the same slope surface. Elevation cancels in
            # the head difference on the common 161 by 41 grid.
            vertical = interpolate(values.reshape(ids.shape), 41)
            key = (row.scene, row.rate_m_d, row.duration_d, row.h_m, row.dt_d)
            heads[key] = interpolate(vertical.T, 161).T

    result = []
    for scene in ("rise", "drawdown"):
        for rate, day in [(1.0, 30), (2.5, 12), (4.5, 7)]:
            for method, unit, levels in [("Mesh", "m", [5, 2.5, 1.25]),
                                         ("Time step", "d", [1, 0.5, 0.25])]:
                for a, b in zip(levels, levels[1:]):
                    left, right = ((a, 0.25), (b, 0.25)) if method == "Mesh" else ((1.25, a), (1.25, b))
                    key = (scene, rate, day)
                    delta = heads[key + left] - heads[key + right]
                    result.append([scene.capitalize(), f"{rate:.1f}", str(day),
                                   method, f"{a}–{b} {unit}", f"{abs(delta).mean():.4f}",
                                   f"{np.sqrt(np.mean(delta**2)):.4f}"])
    return result


def check(table, calculated):
    with (ROOT / table).open(encoding="utf-8-sig", newline="") as stream:
        expected = list(csv.reader(stream))[1:]
    if len(calculated) != len(expected):
        raise ValueError(f"{table}: different row counts")
    for i, (actual, target) in enumerate(zip(calculated, expected), 2):
        if actual != target:
            raise ValueError(f"{table} row {i}: calculated {actual}, expected {target}")
    print(f"{table}: {len(calculated)} rows agree at the reported precision.")


if __name__ == "__main__":
    check("Table_D.2.csv", celia())
    check("Table_D.4.csv", refinement())
