"""Compare the retrained and frozen models on the same four held-out rates."""
import ast
import csv
import json
import math
import os
import shutil
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch

from dataset import tag
from experiment import ARCHIVED, DIRECTIONS, REPRESENTATIVE, ROOT, case_name, now, save_json, sha
from train import load_program, run_dir

METRICS=('pressure_MAE_m','pressure_RMSE_m','pressure_R2','phreatic_MAE_m','phreatic_RMSE_m')
STEADY_CONTROL={
    'rise':'5366a83bb13e302c068ceb7097ac482b4a0d72294ff027aacf7cfe24dc189da8',
    'drawdown':'d278a06266a34e5597f299f448809abdaaf838800ffecb4f513a3bcafe0afd5f',
}


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def csv_rows(path, rows):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def both_finished():
    for d in DIRECTIONS:
        for stage,budget in (('steady',12000),('transient',30000)):
            root=run_dir(d)
            record=read(root/(stage+'_complete.json'))
            assert record['epochs']==budget and sha(root/record['checkpoint'])==record['sha256']


def weights(d,group):
    if group=='retrained':
        base=run_dir(d)
        return ROOT/'sources'/d/'transient.py', base/'steady_initial.pt', base/'checkpoints'/'best_route1.pt'
    base=ROOT/'frozen'/d
    base.mkdir(parents=True,exist_ok=True)
    archived=ARCHIVED/'baseline'/d
    for original,target,digest in ((DIRECTIONS[d]['transient'],base/'transient.py',DIRECTIONS[d]['transient_sha']),
                                   (archived/'best_route1.pt',base/'best_route1.pt',DIRECTIONS[d]['frozen_sha']),
                                   (archived/'steady_initial.pt',base/'steady_initial.pt',STEADY_CONTROL[d])):
        if not target.is_file():
            assert sha(original)==digest,str(original)
            shutil.copy2(original,target)
        assert sha(target)==digest
    return base/'transient.py',base/'steady_initial.pt',base/'best_route1.pt'


def pressure_metrics(error,ref):
    return dict(pressure_MAE_m=float(abs(error).mean()),pressure_RMSE_m=float(np.sqrt((error**2).mean())),
                pressure_R2=float(1.-(error**2).sum()/((ref-ref.mean())**2).sum()))


def load_model(d,group):
    source,sw,tw=weights(d,group)
    m,_=load_program(source,'validation_'+group+'_'+d,sw)
    assert float(m.VG['Ks'])==(.696 if group=='retrained' else .58)
    m.T_MAX=30.
    tree=ast.parse(source.read_text(encoding='utf-8-sig'))
    fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='train_spacetime_causal')
    expr=next(n.value for n in fn.body if isinstance(n,ast.Assign)
              and any(isinstance(t,ast.Name) and t.id=='model' for t in n.targets))
    model=eval(compile(ast.Expression(expr),str(source),'eval'),m.__dict__)
    ck=torch.load(tw,map_location='cpu',weights_only=False)
    model.load_state_dict(ck['model_state'],strict=True)
    model.eval()
    m.STEADY_IC_MODEL.eval()
    for network in (model,m.STEADY_IC_MODEL):
        for p in network.parameters():
            p.requires_grad_(False)
    meta=dict(group=group,direction=d,selected_epoch=int(ck['epoch']),test_optimizer_steps=0,
              K_training_m_d=float(m.VG['Ks']),K_reference_m_d=.696,transient_sha256=sha(tw),
              steady_sha256=sha(sw),source_sha256=sha(source))
    return m,model,meta


def evaluate(d,group):
    dest=ROOT/'evaluation'/d/group
    dest.mkdir(parents=True,exist_ok=True)
    m,net,meta=load_model(d,group)
    nx,nz=DIRECTIONS[d]['line_grid']
    days,cases,predictions=[],[],{}
    for v10 in REPRESENTATIVE:
        case=case_name(v10)
        sign_v=DIRECTIONS[d]['sign']*v10/10
        path=ROOT/'references'/d/(case+'.npz')
        linefile=ROOT/'references'/d/'test_lines'/(tag(d,v10)+'.csv')
        curve=m.build_phreatic_cache_from_table(str(linefile))
        errors,truths,rows=[],[],[]
        with np.load(path) as ref:
            x,z=ref['x'],np.round(ref['z'],5)
            assert ref['rate_m_d']==sign_v and len(x)==6601
            xx=torch.as_tensor(x,dtype=torch.float32,device=m.device).reshape(-1,1)
            zz=torch.as_tensor(z,dtype=torch.float32,device=m.device).reshape(-1,1)
            pressure=[]
            ref_psi=ref['psi']
            for i,dd in enumerate(ref['day']):
                day=int(dd)
                if day==0:
                    continue
                true=ref_psi[i]+(ref['z']-z)
                with torch.no_grad():
                    pred=net(xx,zz,torch.full_like(xx,float(day)),torch.full_like(xx,float(sign_v))).cpu().double().numpy().ravel()
                    xp,zp=m.predict_phreatic_line(net,t_val=float(day),v_val=float(sign_v),nx=nx,nz=nz,method='scan',anchor_endpoints=False)
                assert len(pred)==len(true) and np.isfinite(pred).all() and xp is not None
                xr,zr=curve[day]
                lm=m._safe_line_metrics(xp,zp,xr,zr)
                assert math.isfinite(lm['mae']) and math.isfinite(lm['rmse'])
                e=pred-true
                row=dict(group=group,direction=d,rate_m_d=sign_v,day=day,pressure_nodes=len(true),
                         **pressure_metrics(e,true),phreatic_MAE_m=float(lm['mae']),phreatic_RMSE_m=float(lm['rmse']),
                         phreatic_reference_points_used=int(lm['n']),line_x_min_m=float(lm['x_min']),line_x_max_m=float(lm['x_max']))
                rows.append(row)
                errors.append(e)
                truths.append(true)
                pressure.append(pred.astype(np.float32))
                predictions[f'{case}_line_day{day}']=np.column_stack((xp,zp))
        days.extend(rows)
        predictions[case+'_pressure']=np.array(pressure)
        cases.append(dict(group=group,direction=d,rate_m_d=sign_v,days=len(rows),
                          **pressure_metrics(np.concatenate(errors),np.concatenate(truths)),
                          phreatic_MAE_m=statistics.mean(r['phreatic_MAE_m'] for r in rows),
                          phreatic_RMSE_m=statistics.mean(r['phreatic_RMSE_m'] for r in rows)))
        print(now(),d,group,sign_v,'completed',flush=True)
    assert len(days)==60 and len(cases)==4
    overall={k:statistics.mean(r[k] for r in cases) for k in METRICS}
    np.savez_compressed(dest/'predictions.npz',**predictions)
    csv_rows(dest/'metrics_by_day.csv',days)
    csv_rows(dest/'metrics_by_case.csv',cases)
    save_json(dest/'summary.json',dict(**meta,finished=now(),overall_equal_rate=overall,
              cases=cases,snapshots=len(days),line_grid=[nx,nz],test_rates=[r['rate_m_d'] for r in cases]))


def main():
    both_finished()
    torch.set_num_threads(4)
    start=now()
    for group in ('retrained','frozen'):
        for d in DIRECTIONS:
            dest=ROOT/'evaluation'/d/group
            if not (dest/'summary.json').is_file():
                evaluate(d,group)
    summary=[]
    for d in DIRECTIONS:
        for g in ('retrained','frozen'):
            j=read(ROOT/'evaluation'/d/g/'summary.json')
            summary.append(dict(direction=d,group=g,**j['overall_equal_rate']))
    csv_rows(ROOT/'evaluation'/'overall.csv',summary)
    save_json(ROOT/'evaluation'/'completed.json',dict(started=start,finished=now(),rows=summary))


if __name__=='__main__':
    if '--wait' in sys.argv:
        while any(not (run_dir(d)/'transient_complete.json').is_file() for d in DIRECTIONS):
            time.sleep(15)
    main()
