"""Lossless conversion between readable SEEP/W tables and the training arrays."""
import argparse
import json
from pathlib import Path

import numpy as np

from experiment import DIRECTIONS, RATES, ROOT, case_name, sha


def packed_file(path,ids,x,z,psi,rate):
    np.savez_compressed(path,day=np.arange(len(psi)),node_id=ids,x=x,z=z,psi=psi,rate_m_d=rate)


def convert(direction, export=False, verify_dir=None):
    refs=ROOT/'references'/direction
    refs.mkdir(parents=True,exist_ok=True)
    tables=ROOT/'tables'/direction
    tables.mkdir(parents=True,exist_ok=True)
    mesh=tables/'mesh.csv'
    if export:
        with np.load(refs/'steady.npz') as ref:
            coords=np.column_stack((ref['node_id'],ref['x'],ref['z']))
            np.savetxt(mesh,coords,fmt=['%d','%.17g','%.17g'],delimiter=',',header='node_id,x_m,z_m',comments='')
    coords=np.loadtxt(mesh,delimiter=',',skiprows=1,ndmin=2)
    ids=coords[:,0].astype(int)
    x,z=coords[:,1],coords[:,2]
    for v in (None,*RATES):
        case='steady' if v is None else case_name(v)
        rate=0 if v is None else DIRECTIONS[direction]['sign']*v/10
        path=refs/(case+'.npz')
        table=tables/(case+'.csv')
        if export:
            with np.load(path) as ref:
                assert np.array_equal(x,ref['x']) and np.array_equal(z,ref['z'])
                h=ref['psi']+z
                assert np.array_equal(h,np.round(h,5))
                labels=['node_id']+[f'day{day}_total_head_m' for day in ref['day']]
                np.savetxt(table,np.column_stack((ids,h.T)),fmt=['%d']+['%.5f']*len(h),delimiter=',',
                           header=','.join(labels),comments='')
        # Re-read every public CSV during export, using the same procedure end users run.
        data=np.loadtxt(table,delimiter=',',skiprows=1,ndmin=2)
        assert np.array_equal(ids,data[:,0])
        psi=np.ascontiguousarray(data[:,1:].T-z)
        expected=json.loads((ROOT/'geostudio'/direction/'checked'/(case+'.json')).read_text(encoding='utf-8'))['reference_sha256']
        if export:
            with np.load(path) as ref:
                assert np.array_equal(psi,ref['psi'])
        out=(verify_dir/direction/(case+'.npz')) if verify_dir else path
        if verify_dir:
            out.parent.mkdir(parents=True,exist_ok=True)
        if not export or verify_dir:
            packed_file(out,ids,x,z,psi,rate)
            assert sha(out)==expected,(direction,case,'reference array digest does not match training input')
    print(direction,'all 41 reference files verified',flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--export',action='store_true')
    ap.add_argument('--verify-dir',type=Path)
    ap.add_argument('--xlsx',action='store_true',help='also generate all daily worksheets used in training and validation')
    args=ap.parse_args()
    for d in DIRECTIONS:
        convert(d,args.export,args.verify_dir)
        if args.xlsx:
            from dataset import prepare
            prepare(d)
