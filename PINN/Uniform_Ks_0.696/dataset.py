"""Export the new SEEP/W fields in the formats read by the original training code."""
import argparse
import csv
import importlib.util
import os
from pathlib import Path
import sys
import time
import xml.etree.ElementTree as ET

import numpy as np
from openpyxl import Workbook

from experiment import DIRECTIONS, JOURNAL, ROOT, TRAIN, VALID, REPRESENTATIVE, case_name, now, save_json, sha
from geostudio import project_path

COLUMNS = ('node_id', 'x_m', 'y_m', 'TotalHead', 'pressure_head')


def training_root(direction):
    return ROOT / 'inputs' / direction


def tag(direction, v):
    return f"库水位{DIRECTIONS[direction]['cn']}{v / 10:.1f}md"


def sheet_rows(ref, i):
    ids, x, z, psi = ref['node_id'], ref['x'], ref['z'], ref['psi'][i]
    rounded_z = np.round(z, 5)
    total = psi + z
    return zip(ids.tolist(), x.tolist(), rounded_z.tolist(), total.tolist(), (total-rounded_z).tolist())


def write_sheet(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    wb = Workbook(write_only=True)
    ws = wb.create_sheet('Sheet1')
    ws.append(COLUMNS)
    for row in rows:
        ws.append(row)
    tmp = path.with_suffix('.part.xlsx')
    wb.save(tmp)
    os.replace(tmp, path)


def quads(direction, ids):
    index = {int(node): i for i, node in enumerate(ids)}
    project = Path(__file__).resolve().parents[2] / 'GeoStudio/Ks_0.696' / f'{direction}_40_scenarios.xml'
    els = ET.parse(project).getroot().findall('MeshItems/Elements/EL')
    return np.array([[index[int(j)] for j in el.get('Node').split(',')] for el in els], dtype=int)


def contour(els, x, z, psi):
    """Identical eight-triangle native display subdivision used in the baseline exports."""
    p = psi[els]
    crossed = els[(p.min(axis=1) <= 0) & (p.max(axis=1) >= 0)]
    corners = np.column_stack((x, z, psi))[crossed]
    center = corners.mean(axis=1)
    ring = np.empty((len(corners), 8, 3))
    ring[:, ::2] = corners
    ring[:, 1::2] = (corners + np.roll(corners, -1, axis=1))/2
    centers = np.broadcast_to(center[:, None], ring.shape)
    starts = np.stack((centers, ring, np.roll(ring, -1, axis=1)), axis=2)
    ends = np.roll(starts, -1, axis=2)
    a, b = starts.reshape(-1, 3), ends.reshape(-1, 3)
    switch = a[:,2]*b[:,2] < 0
    u, w = a[switch], b[switch]
    crossing = u + (w-u)*(-u[:,2]/(w[:,2]-u[:,2]))[:,None]
    hits = np.concatenate((a[a[:,2]==0], crossing))
    line = {}
    for xx, zz in hits[:,:2]:
        k = round(float(xx), 10)
        line[k] = max(float(zz), line.get(k, -np.inf))
    pairs = np.array(sorted(line.items()))
    assert len(pairs)>2 and np.isfinite(pairs).all() and pairs[0,0]==0 and pairs[-1,0]==400
    return pairs.T


def check_contour(direction, els, ref):
    archive = JOURNAL / '速率外推0.5与5.5_五模型对比_20261114' / 'extract_geostudio_supplement.py'
    bundled = ROOT/'provenance'/'original_contour_export.py'
    if bundled.is_file():
        archive=bundled
    spec = importlib.util.spec_from_file_location('native_export_reference', archive)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    sample = dict(node_id=ref['node_id'], x=ref['x'], z=ref['z'], psi=ref['psi'][-1])
    expected = mod.subdivided_contour(project_path(direction), sample)
    result = contour(els, sample['x'], sample['z'], sample['psi'])
    np.testing.assert_allclose(result, expected, rtol=0, atol=1e-9)


def write_lines(target, ref, els):
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix('.part')
    with tmp.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(('Day', 'X', 'Y'))
        for day, psi in zip(ref['day'], ref['psi']):
            xx, zz = contour(els, ref['x'], ref['z'], psi)
            writer.writerows((int(day),f'{x:.4f}',f'{z:.4f}') for x,z in zip(xx,zz))
    os.replace(tmp, target)


def reference(direction, case):
    path = ROOT / 'references' / direction / (case+'.npz')
    marker = project_path(direction).parent / 'checked' / (case+'.json')
    for _ in range(240):
        if marker.is_file() and path.is_file():
            with np.load(path) as data:
                return {k:data[k] for k in data.files}
        time.sleep(5)
    raise TimeoutError(f'Missing checked GeoStudio reference {direction} {case}')


def prepare(direction):
    dest = training_root(direction)
    dest.mkdir(parents=True, exist_ok=True)
    steady = reference(direction,'steady')
    with (dest/'steady.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(COLUMNS)
        writer.writerows(sheet_rows(steady,0))
    els = quads(direction,steady['node_id'])
    verified = reference(direction,case_name(27))
    check_contour(direction,els,verified)
    table = []
    for v in sorted(set(TRAIN+VALID+REPRESENTATIVE)):
        case = case_name(v)
        ref = reference(direction,case)
        supervised = v in TRAIN+VALID
        if supervised:
            folder = dest/'fields'/tag(direction,v)
            for i,day in enumerate(ref['day']):
                path = folder/f'Day{int(day)}.xlsx'
                if not path.is_file():
                    write_sheet(path,sheet_rows(ref,i))
        target = (dest/'lines' if supervised else ROOT/'references'/direction/'test_lines') / (tag(direction,v)+'.csv')
        write_lines(target,ref,els)
        table.append(dict(rate=float(ref['rate_m_d']), partition='train' if v in TRAIN else 'validation' if v in VALID else 'test',
                          days=len(ref['day']), nodes=len(ref['node_id']), reference_sha256=sha(ROOT/'references'/direction/(case+'.npz')),line_sha256=sha(target)))
        print(now(),direction,'exported',case,flush=True)
    save_json(dest/'data_ready.json',dict(finished=now(),sources=table,steady_sha256=sha(dest/'steady.csv'),
              tested_native_contour_equivalence=True))


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('direction',choices=DIRECTIONS)
    prepare(ap.parse_args().direction)
