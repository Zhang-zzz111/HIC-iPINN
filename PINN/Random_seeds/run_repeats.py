"""Train and evaluate HIC-iPINN with three random initialization and collocation seeds."""
from __future__ import annotations
import argparse, ast, contextlib, csv, hashlib, importlib.util, inspect, json, math
import os, random, re, shutil, statistics, subprocess, sys, time, traceback, types, platform, html
from pathlib import Path
from datetime import datetime
sys.dont_write_bytecode=True
os.environ.setdefault('MPLBACKEND','Agg')
os.environ.setdefault('PYTHONIOENCODING','utf-8')
for stream in (sys.stdout,sys.stderr):
    if hasattr(stream,'reconfigure'):stream.reconfigure(encoding='utf-8',errors='backslashreplace')
import numpy as np
import torch
ROOT=Path(__file__).resolve().parent
SPECS={}
SPECS['rise']={'source':ROOT/'original_sources/rise.py','source_sha256':'724e761c5a122e1b947e12a85c34032fd56754fd35769217d1af8c3553ad0042','cache':ROOT/'inputs/rise_training.pt','test_cache':ROOT/'inputs/rise_test.pt','checkpoint':ROOT/'baseline/rise/best_route1.pt','checkpoint_sha256':'1b4ea11aff72167ed2338c45286713a83ad711d890359663034a3f454387c6c3','line_nx':401,'line_nz':801}
SPECS['drawdown']={'source':ROOT/'original_sources/drawdown.py','source_sha256':'c72d2f1bc0852e2122775ed4de64200f1a6193ad59aae86a94e5557d5db1900e','cache':ROOT/'inputs/drawdown_training.pt','test_cache':ROOT/'inputs/drawdown_test.pt','checkpoint':ROOT/'baseline/drawdown/best_route1.pt','checkpoint_sha256':'fc4c31aec5006808c9136e5839782f76aab926b3ff3d3d71cfb1d8cf0ea12c0a','line_nx':201,'line_nz':401}
SEEDS=(2025,2026,2027)
METRICS=('pressure_MAE_m','pressure_RMSE_m','pressure_R2','phreatic_MAE_m','phreatic_RMSE_m')
def now():return datetime.now().astimezone().isoformat(timespec='seconds')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,obj):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+'.tmp')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8');os.replace(tmp,p)
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def fingerprint(obj):
    h=hashlib.sha256()
    def visit(x):
        if isinstance(x,dict):
            for k in sorted(x,key=str):h.update(repr(k).encode());visit(x[k])
        elif isinstance(x,(tuple,list)):
            h.update(type(x).__name__.encode())
            for y in x:visit(y)
        elif isinstance(x,np.ndarray):
            h.update(str(x.shape).encode());h.update(str(x.dtype).encode());h.update(x.tobytes())
        elif torch.is_tensor(x):visit(x.detach().cpu().numpy())
        else:h.update(repr(x).encode())
    visit(obj);return h.hexdigest()
def copy_verified(src,dst):
    src,dst=Path(src),Path(dst);dst.parent.mkdir(parents=True,exist_ok=True)
    if dst.exists():assert sha(src)==sha(dst),f'Snapshot differs: {dst}'
    else:shutil.copy2(src,dst)

def load_module(direction,seed):
    p=ROOT/'sources'/direction/f'seed_{seed}.py'
    source=SPECS[direction]['source'].read_text(encoding='utf-8-sig')
    assert source.count('SEED = 2025')==1
    assert p.read_text(encoding='utf-8')==source.replace('SEED = 2025',f'SEED = {seed}',1)
    tree=ast.parse(p.read_text(encoding='utf-8'))
    # Storage relocation only. Never execute original __main__ Excel paths.
    nodes=[n for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='STEADY_CKPT_PATH' for t in n.targets)]
    assert len(nodes)==1
    nodes[0].value=ast.Constant(str(ROOT/'baseline'/direction/'steady_initial.pt'))
    tree=ast.fix_missing_locations(tree)
    name=f'hic_{direction}_{seed}';m=types.ModuleType(name);m.__file__=str(p);sys.modules[name]=m
    exec(compile(tree,str(p),'exec'),m.__dict__)
    assert m.device.type=='cuda','CUDA GPU is required; no silent CPU training fallback.'
    assert m.SEED==seed
    return m
def get_rng():return {'torch':torch.get_rng_state(),'cuda':torch.cuda.get_rng_state_all(),'numpy':np.random.get_state(),'python':random.getstate()}
def set_rng(s):
    torch.set_rng_state(s['torch']);torch.cuda.set_rng_state_all(s['cuda'])
    np.random.set_state(s['numpy']);random.setstate(s['python'])
def same_rng(a,b):
    return torch.equal(a['torch'],b['torch']) and all(torch.equal(x,y) for x,y in zip(a['cuda'],b['cuda'])) and all(np.array_equal(x,y) for x,y in zip(a['numpy'],b['numpy']))
def new_model(m):
    tree=ast.parse(inspect.getsource(m.train_spacetime_causal))
    n=next(n for n in tree.body[0].body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='model' for t in n.targets))
    return eval(compile(ast.Expression(n.value),'<original constructor>','eval'),m.__dict__)
def probe(m):
    rng=get_rng();model=new_model(m);mh=fingerprint(model.state_dict())
    pts=m.sample_interior_day_parametric(128,0.,1.);ph=fingerprint(pts)
    del model,pts
    set_rng(rng)
    return {'initial_model_sha256':mh,'collocation_probe_sha256':ph}
def frozen(d):return torch.load(ROOT/'inputs'/f'{d}_training.pt',map_location='cpu',weights_only=False)

def audit():
    assert torch.cuda.is_available(),'CUDA is unavailable. Use the documented PyTorch environment before training.'
    expected=read(ROOT/'environment_reference.json')
    actual={'python':sys.version,'torch':torch.__version__,'numpy':np.__version__,
            'gpu':torch.cuda.get_device_name(),'cuda':torch.version.cuda,'platform':platform.platform(),
            'cpu_threads':torch.get_num_threads()}
    if torch.__version__!=expected['torch'] or np.__version__!=expected['numpy']:
        print('[ENVIRONMENT WARNING] Versions differ from the original machine. See environment_reference.json.',flush=True)
    # Verify bundled inputs and source bytes; all reads are inside this package.
    for item in read(ROOT/'payload_hashes.json')['files']:
        p=(ROOT/item['path']).resolve()
        assert p.is_relative_to(ROOT.resolve()) and p.is_file(),item['path']
        assert sha(p)==item['sha256'],f'Changed bundled input: {item["path"]}'
    records={}
    for d,sp in SPECS.items():
        original=read(ROOT/'provenance/original_audit'/f'{d}.json')
        assert sha(sp['source'])==sp['source_sha256'] and sha(sp['checkpoint'])==sp['checkpoint_sha256']
        b=frozen(d);test=torch.load(sp['test_cache'],map_location='cpu',weights_only=False)
        assert b['kwargs']['epochs']==30000
        assert sha(sp['cache'])==original['training_cache_sha256']
        assert fingerprint(test['test'])==original['test_fingerprint']
        assert fingerprint(test['test_phreatic'])==original['test_phreatic_fingerprint']
        assert sum(len(days) for days in test['test'].values())==60
        for key,value in original['data_fingerprints'].items():assert fingerprint(b['kwargs'][key])==value
        probes={}
        for seed in SEEDS:
            m=load_module(d,seed);m.T_MAX=float(b['tmax'])
            assert sha(m.STEADY_CKPT_PATH)==original['steady_sha256']
            effective={k:v.default for k,v in inspect.signature(m.train_spacetime_causal).parameters.items() if v.default is not inspect.Parameter.empty}
            effective.update(b['kwargs']);effective={k:v for k,v in effective.items() if not k.startswith('preloaded_')}
            effective['ckpt_dir']='<isolated seed output>'
            assert json.dumps(effective,sort_keys=True)==json.dumps(original['effective_training_hyperparameters'],sort_keys=True)
            probes[str(seed)]=probe(m)
        assert len({p['initial_model_sha256'] for p in probes.values()})==3
        assert len({p['collocation_probe_sha256'] for p in probes.values()})==3
        records[d]={**original,'source':str(sp['source']),'probes':probes,'machine_runtime':actual,
                    'storage_relocation':'STEADY_CKPT_PATH redirected in memory to bundled identical checkpoint; mathematical functions unchanged'}
        save(ROOT/'audit'/f'{d}.json',records[d]);print('[AUDIT PASSED]',d,flush=True)
    save(ROOT/'manifest.json',{'created_at':now(),'seeds':list(SEEDS),'new_seeds':[2026,2027],
        'new_training_runs':4,'epochs_each':30000,'fresh_start_on_this_computer':True,
        'baseline_retrained':False,'initial_field_retrained':False,
        'partial_old_seed2026_included_in_statistics':False,'runtime':actual,'directions':records})
class Progress:
    def __init__(self,stream,out,info):self.stream,self.out,self.info,self.buffer,self.started=stream,out,info,'',time.perf_counter()
    def write(self,s):
        self.stream.write(s);self.stream.flush();self.buffer+=s
        while '\n' in self.buffer:
            line,self.buffer=self.buffer.split('\n',1)
            m=re.search(r'Ep\s*(\d+)\s*/\s*(\d+).*Loss=([\d.eE+\-]+|nan|inf)',line)
            if m:
                assert math.isfinite(float(m.group(3))),line
                save(self.out/'progress.json',{**self.info,'status':'training','epoch':int(m.group(1)),
                     'total_epochs':int(m.group(2)),'elapsed_seconds':time.perf_counter()-self.started,'updated_at':now(),'last_log':line})
        return len(s)
    def flush(self):self.stream.flush()
def train(d,seed):
    assert seed in (2026,2027),'2025 must not be retrained.'
    out=ROOT/'runs'/d/f'seed_{seed}';out.mkdir(parents=True,exist_ok=True)
    assert not (out/'training_result.json').exists(),'Completed training exists.'
    assert not (out/'config.json').exists(),'A partial run exists. Archive its folder before an explicitly chosen fresh restart.'
    assert not (out/'checkpoints/best_route1.pt').exists(),'Partial run exists; do not silently restart.'
    rec=read(ROOT/'audit'/f'{d}.json')
    assert sha(SPECS[d]['source'])==rec['source_sha256']
    assert sha(ROOT/'inputs'/f'{d}_training.pt')==rec['training_cache_sha256']
    m=load_module(d,seed);assert sha(m.STEADY_CKPT_PATH)==rec['steady_sha256']
    b=frozen(d);m.T_MAX=float(b['tmax']);kwargs=b['kwargs'];kwargs['ckpt_dir']=str(out/'checkpoints')
    assert kwargs['epochs']==30000
    actual=probe(m);assert actual==rec['probes'][str(seed)]
    info={'direction':d,'seed':seed,'pid':os.getpid(),'started_at':now(),'epochs':30000,'fresh_training':True,
          'source_sha256':sha(ROOT/'sources'/d/f'seed_{seed}.py'),'data_sha256':rec['training_cache_sha256'],
          'steady_sha256':rec['steady_sha256'],'cuda':torch.cuda.get_device_name(),'torch':torch.__version__,
          'cpu_threads':torch.get_num_threads(),'cudnn_benchmark':torch.backends.cudnn.benchmark,'python':sys.version,'cuda_runtime':torch.version.cuda,'numpy':np.__version__,**actual}
    save(out/'config.json',info);started=time.perf_counter()
    with contextlib.redirect_stdout(Progress(sys.stdout,out,info)):model,_=m.train_spacetime_causal(**kwargs)
    torch.cuda.synchronize();cp=out/'checkpoints/best_route1.pt';ck=torch.load(cp,map_location='cpu',weights_only=False)
    assert all(torch.isfinite(x).all() for x in ck['model_state'].values())
    assert all(torch.equal(x.detach().cpu(),ck['model_state'][k].cpu()) for k,x in model.state_dict().items())
    result={**info,'status':'training_complete','finished_at':now(),'train_seconds':time.perf_counter()-started,
            'best_epoch':int(ck['epoch']),'best_validation_score':float(ck['score']),'checkpoint':str(cp),'checkpoint_sha256':sha(cp)}
    save(out/'training_result.json',result);save(out/'progress.json',result)
    print('[TRAINING COMPLETE]',d,seed,result['best_epoch'],flush=True)
def field(m,model,x,z,day,v):
    values=[]
    for j in range(0,len(x),8192):
        xx=torch.as_tensor(np.asarray(x)[j:j+8192],dtype=torch.float32,device=m.device).reshape(-1,1)
        zz=torch.as_tensor(np.asarray(z)[j:j+8192],dtype=torch.float32,device=m.device).reshape(-1,1)
        with torch.no_grad():pp=model(xx,zz,torch.full_like(xx,float(day)),torch.full_like(xx,float(v)))
        values.append(pp.cpu().double().numpy().ravel())
    out=np.concatenate(values);assert np.isfinite(out).all();return out
def errors(e,y):
    e,y=np.asarray(e).ravel(),np.asarray(y).ravel()
    return {'pressure_MAE_m':float(np.abs(e).mean()),'pressure_RMSE_m':float(np.sqrt(np.mean(e*e))),
            'pressure_R2':float(1.-np.sum(e*e)/np.sum((y-y.mean())**2))}
def write_csv(p,rows):
    if not rows:return
    p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def evaluate(d,seed):
    out=ROOT/'evaluation'/d/f'seed_{seed}'
    if (out/'summary.json').exists():return
    sp=SPECS[d]
    cp=ROOT/'baseline'/d/'best_route1.pt' if seed==2025 else ROOT/'runs'/d/f'seed_{seed}'/'checkpoints/best_route1.pt'
    if seed!=2025:assert read(cp.parents[1]/'training_result.json')['status']=='training_complete'
    m=load_module(d,seed);b=frozen(d);m.T_MAX=float(b['tmax'])
    ck=torch.load(cp,map_location='cpu',weights_only=False);model=new_model(m)
    model.load_state_dict(ck['model_state'],strict=True);model.eval()
    bundle=torch.load(ROOT/'inputs'/f'{d}_test.pt',map_location='cpu',weights_only=False)
    rows,cases,arrays=[],[],{}
    for v,days in sorted(bundle['test'].items(),key=lambda kv:abs(kv[0])):
        ee,yy,lr=[],[],[]
        for day,(x,z,y,_) in sorted(days.items()):
            y=np.asarray(y).ravel();pred=field(m,model,x,z,day,v);e=pred-y
            xp,zp=m.predict_phreatic_line(model,t_val=float(day),v_val=float(v),nx=sp['line_nx'],nz=sp['line_nz'],method='scan',anchor_endpoints=False)
            assert xp is not None and len(xp)>=2,f'Missing line {d} {seed} {v} {day}'
            xr,zr=bundle['test_phreatic'][v][day];lm=m._safe_line_metrics(xp,zp,xr,zr)
            assert all(math.isfinite(float(lm[k])) for k in ('mae','rmse'))
            row={'direction':d,'seed':seed,'rate_m_d':abs(v),'day':int(day),'pressure_nodes':len(y),
                 **errors(e,y),'phreatic_MAE_m':float(lm['mae']),'phreatic_RMSE_m':float(lm['rmse'])}
            rows.append(row);lr.append(row);ee.append(e);yy.append(y)
            key=f'v{abs(v):g}_day{day}';arrays[key+'_pressure']=pred;arrays[key+'_line']=np.column_stack((xp,zp))
        cases.append({'direction':d,'seed':seed,'rate_m_d':abs(v),'snapshots':len(days),**errors(np.concatenate(ee),np.concatenate(yy)),
             'phreatic_MAE_m':statistics.mean(r['phreatic_MAE_m'] for r in lr),'phreatic_RMSE_m':statistics.mean(r['phreatic_RMSE_m'] for r in lr)})
        print('[EVALUATION]',d,seed,abs(v),flush=True)
    overall={k:statistics.mean(r[k] for r in cases) for k in METRICS}
    result={'direction':d,'seed':seed,'selected_epoch':int(ck['epoch']),'checkpoint':str(cp),'checkpoint_sha256':sha(cp),
       'overall_equal_rate':overall,'by_case':cases,'snapshots':len(rows),'line_grid':[sp['line_nx'],sp['line_nz']],
       'finished_at':now(),'optimizer_updates':0}
    out.mkdir(parents=True,exist_ok=True);write_csv(out/'metrics_by_day.csv',rows);write_csv(out/'metrics_by_case.csv',cases)
    np.savez_compressed(out/'predictions.npz',**arrays);save(out/'summary.json',result)
def aggregate():
    rows,summary=[],[];complete=True
    for d in SPECS:
        results=[]
        for seed in SEEDS:
            p=ROOT/'evaluation'/d/f'seed_{seed}'/'summary.json'
            if p.exists():results.append(read(p))
        if len(results)!=3:complete=False
        for r in results:rows.append({'direction':d,'seed':r['seed'],'selected_epoch':r['selected_epoch'],**r['overall_equal_rate']})
        if len(results)!=3:continue
        for rate in ['overall',0.8,2.7,4.5,4.7]:
            for metric in METRICS:
                vals=[r['overall_equal_rate'][metric] if rate=='overall' else next(c[metric] for c in r['by_case'] if c['rate_m_d']==rate) for r in results]
                summary.append({'direction':d,'rate_m_d':rate,'metric':metric,'n_seeds':3,'mean':statistics.mean(vals),
                   'sample_std_ddof1':statistics.stdev(vals),'seed_2025':vals[0],'seed_2026':vals[1],'seed_2027':vals[2]})
    write_csv(ROOT/'results/per_seed_metrics.csv',rows);write_csv(ROOT/'results/mean_std_metrics.csv',summary)
    export_tables()
    save(ROOT/'results/aggregation_status.json',{'status':'complete' if complete else 'partial','completed_evaluations':len(rows),
         'expected_evaluations':6,'updated_at':now(),'n_seeds_expected':3})
def controller():
    audit()  # Validate source, data, configuration and local random probes before a fresh batch.
    lock=ROOT/'controller.lock'
    with lock.open('x',encoding='utf-8') as f:f.write(str(os.getpid()))
    jobs=[('evaluate',d,2025) for d in SPECS]
    for seed in (2026,2027):
        for d in SPECS:jobs.extend([('train',d,seed),('evaluate',d,seed)])
    try:
        for index,(action,d,seed) in enumerate(jobs):
            done=ROOT/'runs'/d/f'seed_{seed}'/'training_result.json' if action=='train' else ROOT/'evaluation'/d/f'seed_{seed}'/'summary.json'
            if done.exists():continue
            log=ROOT/'logs'/f'{action}_{d}_{seed}.log';log.parent.mkdir(parents=True,exist_ok=True)
            with log.open('a',encoding='utf-8') as out:
                cmd=[sys.executable,'-u',str(Path(__file__)),action,'--direction',d,'--seed',str(seed)]
                child=subprocess.Popen(cmd,cwd=ROOT,stdout=out,stderr=subprocess.STDOUT,
                    env={**os.environ,'PYTHONIOENCODING':'utf-8'},creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
                save(ROOT/'status.json',{'status':'running','stage':action,'direction':d,'seed':seed,'controller_pid':os.getpid(),
                    'worker_pid':child.pid,'job_index':index+1,'job_count':len(jobs),'updated_at':now(),'log':str(log)})
                code=child.wait()
            if code:raise RuntimeError(f'{action} {d} {seed}: exit {code}; {log}')
            aggregate()
        for d,sp in SPECS.items():
            assert sha(sp['source'])==sp['source_sha256'] and sha(sp['checkpoint'])==sp['checkpoint_sha256']
        aggregate();save(ROOT/'status.json',{'status':'complete','new_training_runs':4,'total_seeds_per_direction':3,'finished_at':now()})
    except Exception:
        save(ROOT/'status.json',{'status':'failed','error':traceback.format_exc(),'updated_at':now()});raise
    finally:lock.unlink(missing_ok=True)

def export_tables():
    """Publish exact-value tables; leave new seed cells missing until completed."""
    labels={'rise':'上升','drawdown':'下降'}
    headings={'pressure_MAE_m':'压力水头 MAE (m)','pressure_RMSE_m':'压力水头 RMSE (m)',
              'pressure_R2':'压力水头 R²','phreatic_MAE_m':'浸润线 MAE (m)','phreatic_RMSE_m':'浸润线 RMSE (m)'}
    raw=[];summary=[]
    for d in SPECS:
        results={}
        for seed in SEEDS:
            p=ROOT/'evaluation'/d/f'seed_{seed}'/'summary.json'
            if p.exists():results[seed]=read(p)
            row={'工况':labels[d],'随机种子':seed,'选定轮数':results[seed]['selected_epoch'] if seed in results else '',
                 '状态':'已完成' if seed in results else '待完成'}
            row.update({headings[k]:results[seed]['overall_equal_rate'][k] if seed in results else '' for k in METRICS});raw.append(row)
        for rate in ['整体',0.8,2.7,4.5,4.7]:
            row={'工况':labels[d],'速率 (m/d)':rate,'完成种子数':len(results),'计划种子数':3}
            for k in METRICS:
                vals=[]
                for seed in SEEDS:
                    if seed in results:
                        r=results[seed]
                        vals.append(r['overall_equal_rate'][k] if rate=='整体' else next(c[k] for c in r['by_case'] if c['rate_m_d']==rate))
                row[headings[k]+' 均值']=statistics.mean(vals) if len(vals)==3 else ''
                row[headings[k]+' 标准差']=statistics.stdev(vals) if len(vals)==3 else ''
            summary.append(row)
    write_csv(ROOT/'results/Table_S1_individual_seeds.csv',raw)
    write_csv(ROOT/'results/Table_R14_mean_std_numeric.csv',summary)
    def fmt(x,k):return f'{x:.6f}' if k=='pressure_R2' else f'{x:.5f}'
    def table(rows):
        head='<tr>'+''.join('<th>'+html.escape(str(x))+'</th>' for x in rows[0])+'</tr>'
        body=''.join('<tr>'+''.join('<td>'+html.escape(str(x))+'</td>' for x in row)+'</tr>' for row in rows[1:])
        return '<table><thead>'+head+'</thead><tbody>'+body+'</tbody></table>'
    main=[['工况','n',*[headings[k] for k in METRICS]]]
    detail=[['工况','速率 (m/d)','n',*[headings[k] for k in METRICS]]]
    for row in summary:
        values=[]
        for k in METRICS:
            mu,sd=row[headings[k]+' 均值'],row[headings[k]+' 标准差']
            values.append(fmt(mu,k)+' ± '+fmt(sd,k) if mu!='' else '待三组完成')
        target=main if row['速率 (m/d)']=='整体' else detail
        target.append([row['工况'],*([row['速率 (m/d)']] if target is detail else []),f"{row['完成种子数']}/3",*values])
    rawview=[list(raw[0])]
    for row in raw:
        rawview.append([row[k] if not isinstance(row[k],float) else f'{row[k]:.6f}' for k in row])
    css='body{font:15px/1.6 system-ui,"Microsoft YaHei",sans-serif;max-width:1400px;margin:36px auto;padding:0 24px;color:#172b3a}table{border-collapse:collapse;width:100%;margin:16px 0 30px}th,td{border:1px solid #ccd6df;padding:10px;text-align:center}th{background:#e8eff6}h1{font-size:25px}h2{font-size:20px}p{color:#485b69}.note{border-left:4px solid #6486a4;padding:8px 16px;background:#f5f8fb}'
    text='<html lang="zh-CN"><meta charset="utf-8"><title>审稿意见14：随机种子稳健性</title><style>'+css+'</style><body>'
    text+='<h1>审稿意见14：三组随机种子结果表</h1><p>2025 为已有完整结果；2026、2027 为另一台电脑从头训练的新增实验。此页面由程序根据实际完成结果更新。</p>'
    text+='<h2>正文主表：整体表现，均值 ± 样本标准差</h2>'+table(main)
    text+='<p class="note">同一工况内，先计算每个种子的指标，再对三组种子计算均值和样本标准差（ddof=1）。不足三组时不输出均值或标准差；空缺不代表零误差。</p>'
    text+='<h2>附表：各测试速率，均值 ± 样本标准差</h2>'+table(detail)
    text+='<h2>原始记录：每个种子的整体指标</h2>'+table(rawview)
    text+='<p>压力水头指标：每个速率内合并全部测试时刻和节点，再对四个速率等权平均。浸润线指标：每个速率内平均逐时刻指标，再对四个速率等权平均。上升和下降分开报告。θr=0.08，θs=0.45，Ks=0.58 m/d。</p>'
    text+='<p>60个瞬态场/方向，每场6601节点；速率0.8、2.7、4.5、4.7 m/d；不含Day 0及4.5 m/d的Day 7。原浸润线提取方法保留，上升401×801、下降201×401。</p></body></html>'
    (ROOT/'results/final_tables.html').write_text(text,encoding='utf-8')

def verify_baseline():
    """Forward-only migration test; no optimizer or training invoked."""
    report=[]
    for d in SPECS:
        m=load_module(d,2025);m.T_MAX=float(frozen(d)['tmax'])
        ck=torch.load(SPECS[d]['checkpoint'],map_location='cpu',weights_only=False)
        model=new_model(m);model.load_state_dict(ck['model_state'],strict=True);model.eval()
        test=torch.load(SPECS[d]['test_cache'],map_location='cpu',weights_only=False)
        v=4.7 if d=='rise' else -4.7;day=6
        x,z,y,_=test['test'][v][day];p=field(m,model,x,z,day,v)
        saved=np.load(ROOT/'evaluation'/d/'seed_2025/predictions.npz')
        old=saved[f'v{abs(v):g}_day{day}_pressure'];diff=float(np.max(abs(old-p)))
        assert np.allclose(old,p,rtol=1e-5,atol=1e-4),f'Migration forward predictions differ for {d}'
        report.append({'direction':d,'day':day,'rate':v,'max_prediction_difference_m':diff,'nodes':len(p),'optimizer_updates':0})
    save(ROOT/'validation/baseline_forward_test.json',{'passed':True,'tests':report,'at':now()})
    print(json.dumps(report,ensure_ascii=False),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['audit','train','evaluate','aggregate','controller','tables','verify-baseline'])
    p.add_argument('--direction',choices=list(SPECS));p.add_argument('--seed',type=int,choices=SEEDS);a=p.parse_args()
    torch.set_num_threads(8)
    if a.action=='audit':audit()
    elif a.action=='controller':controller()
    elif a.action=='aggregate':aggregate()
    elif a.action=='tables':export_tables()
    elif a.action=='verify-baseline':verify_baseline()
    else:
        if a.direction is None or a.seed is None:p.error('--direction and --seed required')
        if a.action=='train':train(a.direction,a.seed)
        else:evaluate(a.direction,a.seed)
