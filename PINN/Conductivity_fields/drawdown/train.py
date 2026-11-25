"""Audited reviewer-11 HIC-iPINN training; all outputs are isolated.

Reference generation must pass before any initial-field fitting or training.
The transient architecture, complete seepage-face residual, schedules and
validation selection are inherited from the frozen 2026-11-11 source.
"""
from pathlib import Path
import argparse, ast, copy, importlib.util, inspect, json, math, os, random, re, subprocess, sys, time, traceback
os.environ.setdefault('MPLBACKEND','Agg')
os.environ.setdefault('PYTHONIOENCODING','utf-8')
for stream in (sys.stdout,sys.stderr):
    if hasattr(stream,'reconfigure'):stream.reconfigure(encoding='utf-8',errors='backslashreplace')
import numpy as np
import pandas as pd
import torch
from scipy.interpolate import RegularGridInterpolator
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "GeoStudio/hydraulic_sensitivity/scripts"))
import review11_reference as base
from review11_vg_reference import CASES

ROOT = Path(__file__).resolve().parent
REPOSITORY = ROOT.parents[2]
DATA = Path(os.environ.get("HIC_CONDUCTIVITY_DATA", ROOT))
OUTPUT = Path(os.environ.get("HIC_CONDUCTIVITY_OUTPUT", REPOSITORY / "outputs/conductivity_drawdown"))
BASE_MODEL = REPOSITORY / "PINN/HIC-iPINN/drawdown/model.py"
CASES_HIC={'H0':('vg_uniform_multirate',0.),'H1':('heter_cv03',.3),'H2':('heter_cv06',.6)}
DAY_FRACS=(.05,.1,.2,.3,.4,.5,.6,.7,.8,.9,.95)
XTARGETS=(1.,3.,5.,8.,12.,16.,20.,30.,40.,60.,100.,200.,300.,380.)

def seed_all(seed=2025):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)

def import_file(path,name):
    spec=importlib.util.spec_from_file_location(name,path)
    m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m)
    return m

def gate():
    for group, _ in CASES_HIC.values():
        with np.load(DATA / "references" / group / "drawdown_2p7.npz") as data:
            if list(data["day"]) != list(range(12)) or data["psi"].shape != (12, 6601):
                raise ValueError(f"Incomplete drawdown reference for {group}")


def mesh_index():
    grid = np.loadtxt(REPOSITORY / "GeoStudio/mesh/mesh_nodes_6601.csv", delimiter=",", skiprows=1)
    nodes = np.loadtxt(REPOSITORY / "GeoStudio/mesh/mesh_elements_6400.csv", delimiter=",", skiprows=1, dtype=int)[:, 1:]
    index = {int(row[0]): i for i, row in enumerate(grid)}
    return grid, np.array([[index[node] for node in element] for element in nodes])


def display_line(grid,elements,psi):
    """Same 8-triangle Q1 display subdivision as the verified native extractor."""
    c=np.column_stack([grid[:,1:],psi])[elements]
    c=c[(c[:,:,2].min(axis=1)<=0)&(c[:,:,2].max(axis=1)>=0)]
    ring=np.empty((len(c),8,3));ring[:,::2]=c;ring[:,1::2]=(c+np.roll(c,-1,axis=1))/2
    center=np.broadcast_to(c.mean(axis=1)[:,None,:],ring.shape)
    tris=np.stack([center,ring,np.roll(ring,-1,axis=1)],axis=2).reshape(-1,3,3)
    points=[]
    for j in range(3):
        a,b=tris[:,j],tris[:,(j+1)%3]
        points.append(a[a[:,2]==0,:2])
        select=a[:,2]*b[:,2]<0;a,b=a[select],b[select]
        points.append((a+(b-a)*(-a[:,2]/(b[:,2]-a[:,2]))[:,None])[:,:2])
    pts=np.concatenate(points); xs=np.round(pts[:,0],10)
    unique,inverse=np.unique(xs,return_inverse=True);zs=np.full(len(unique),-np.inf)
    np.maximum.at(zs,inverse,pts[:,1]);assert np.isfinite(zs).all()
    return unique,zs

def column_line(grid,psi):
    xs=np.unique(grid[:,1]);heights=[]
    for x in xs:
        ids=np.where(grid[:,1]==x)[0];ids=ids[np.argsort(grid[ids,2])]
        z,p=grid[ids,2],np.asarray(psi)[ids]
        crossing=np.where((p[:-1]>=0)&(p[1:]<0))[0]
        if not len(crossing):raise ValueError(('No phreatic crossing',x))
        k=crossing[-1];heights.append(z[k]-p[k]*(z[k+1]-z[k])/(p[k+1]-p[k]))
    return xs,np.array(heights)

def sparse_days(cache):
    days=sorted(cache)
    if len(days)<=len(DAY_FRACS):return cache
    chosen={min(days,key=lambda d:abs(d-round(f*max(days)))) for f in DAY_FRACS}
    if 0 in cache:chosen.add(0)
    return {d:cache[d] for d in sorted(chosen)}

def prepare():
    gate()
    if all((DATA / "data_cache" / (label + ".pt")).is_file() for label in CASES_HIC):
        return
    tree=ast.parse(BASE_MODEL.read_text(encoding='utf-8-sig'))
    fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='sparsify_field_cache_by_xz')
    ns={'np':np};exec(compile(ast.Module(body=[fn],type_ignores=[]),'<original spatial sampler>','exec'),ns)
    sparsify=ns[fn.name]
    original=torch.load(REPOSITORY/'PINN/HIC-iPINN/drawdown/training/hic.pt',map_location='cpu',weights_only=False)
    grid,elements=mesh_index()
    (DATA / 'data_cache').mkdir(parents=True, exist_ok=True)
    for label,(group,cv) in CASES_HIC.items():
        out=DATA/'data_cache'/(label+'.pt')
        if out.exists():
            continue
        kw={k:copy.deepcopy(v) for k,v in original['kwargs'].items() if not k.startswith('preloaded_')}
        train={};validation={};phreatic={};sources=[]
        for rate in (1.,2.,3.,1.5,2.5):
            path=DATA/'references'/group/('drawdown_'+str(rate).replace('.','p')+'.npz')
            data=np.load(path);cache={};lines={}
            assert np.array_equal(data['node_id'],grid[:,0])
            for day,pressure in zip(data['day'],data['psi']):
                scale=max(float(np.percentile(abs(pressure),95)),1.)
                cache[int(day)]=(data['x'],data['z'],pressure,scale)
                if rate in (1.,2.,3.):lines[int(day)]=display_line(grid,elements,pressure)
            if rate in (1.,2.,3.):
                train[-rate]=sparsify(sparse_days(cache),x_targets=XTARGETS,x_tol=3.,z_mode='fraction',z_fracs=(.15,.35,.55,.75,.9))
                phreatic[-rate]=sparse_days(lines)
            else:validation[-rate]=cache
            sources.append({'path':str(path),'sha256':base.sha(path),'role':'training' if rate in (1.,2.,3.) else 'validation'})
        kw.update(preloaded_field_cache=train,preloaded_val_field_cache=validation,preloaded_phreatic_cache=phreatic)
        assert set(train)=={-1.,-2.,-3.} and set(validation)=={-1.5,-2.5}
        assert -2.7 not in train and -2.7 not in validation and -2.7 not in phreatic
        out.parent.mkdir(parents=True,exist_ok=True)
        torch.save({'kwargs':kw,'sources':sources,'tmax':30.,'case':label,'group':group,'cv':cv},out)
        base.save(out.with_suffix('.json'),{'case':label,'group':group,'cv':cv,'theta_r':.08,'sources':sources,
                  'training':{str(v):{str(d):len(e[0]) for d,e in c.items()} for v,c in train.items()},
                  'validation':{str(v):list(c) for v,c in validation.items()},'transient_test_labels_excluded_from_training_and_validation_caches':True,
                  'sampling':'Original sparse day fractions and spatial monitoring-point selection; native Q1 display contour for training phreatic data',
                  'epochs':kw['epochs'],'source_sha256':base.sha(BASE_MODEL)})
        print('[PREPARED]',label,flush=True)

def tensor(values,device):
    return torch.as_tensor(np.asarray(values),dtype=torch.float32,device=device).reshape(-1,1)

def fit_initial(label):
    group,cv=CASES_HIC[label]
    dest=ROOT/'initial_models'/label/'steady_initial.pt';report=dest.with_suffix('.json')
    if dest.is_file():
        return
    gate();seed_all()
    m=import_file(BASE_MODEL,'review11_initial_'+label)
    initial_path = DATA/'references'/group/'drawdown_2p7.npz'
    with np.load(initial_path) as reference:
        data = {key:reference[key] for key in ('x', 'z', 'psi')}
    x,z,y=[tensor(v,m.device) for v in (data['x'],data['z'],data['psi'][0])]
    model=copy.deepcopy(m.STEADY_IC_MODEL)
    initializer=str(m.STEADY_CKPT_PATH)
    if label=='H2':
        earlier=ROOT/'initial_models/H1/steady_initial.pt'
        earlier_report=earlier.with_suffix('.json')
        if earlier_report.exists():
            verified=json.loads(earlier_report.read_text(encoding='utf-8'))
            assert verified['status']=='PASS' and base.sha(earlier)==verified['sha256']
            model.load_state_dict(torch.load(earlier,map_location=m.device,weights_only=False)['model_state'])
            initializer=str(earlier)
            print('[INITIAL H2] Warm start from the verified H1 steady network; fitting H2 own GeoStudio field.',flush=True)
    for p in model.parameters():p.requires_grad_(True)
    model.train();opt=torch.optim.Adam(model.parameters(),lr=1e-4)
    best=float('inf');best_state=None;started=time.monotonic();epoch=0
    progress=dest.with_name('fit_progress.pt')
    if progress.exists():
        prior=torch.load(progress,map_location=m.device,weights_only=False)
        assert prior['reference_sha256']==base.sha(DATA/'references'/group/'drawdown_2p7.npz')
        model.load_state_dict(prior['model_state']);best_state=copy.deepcopy(model.state_dict())
        with torch.no_grad():best=float(abs(model(x,z)-y).mean())
        print(f'[INITIAL {label}] Resume known-field fit, MAE={best:.6f}',flush=True)
    for epoch in (range(1,8001) if best_state is None else []):
        opt.zero_grad(set_to_none=True);pred=model(x,z);loss=torch.mean((pred-y)**2);loss.backward();opt.step()
        if epoch%100==0:
            with torch.no_grad():mae=float(abs(model(x,z)-y).mean())
            if mae<best:best=mae;best_state=copy.deepcopy(model.state_dict())
            if epoch%500==0:print(f'[INITIAL {label}] step={epoch} nodal_MAE={mae:.6f} m',flush=True)
            if best<.002:break
        if epoch in (2000,5000):
            for g in opt.param_groups:g['lr']*=.2
    assert best_state is not None;model.load_state_dict(best_state)
    # LBFGS refines only the known t=0 field; no transient/test labels are used.
    if best>.00495:
        # Double precision prevents small head corrections from disappearing
        # in the line search of an already accurate, warm-started steady model.
        model.double();xd,zd,yd=x.double(),z.double(),y.double();calls=[0]
        mask=xd[:,0]<400.;fac=(400.-xd[mask])/400.
        target_delta=(yd[mask]-(195.-zd[mask]))/fac
        assert float(abs(target_delta).max())<m.PSI_RANGE
        target_net=torch.atanh(target_delta/m.PSI_RANGE)
        inputs_net=torch.cat([2*xd[mask]/400.-1.,2*(zd[mask]-120.)/100.-1.],dim=1)
        refinement_best=best
        refinement_state=copy.deepcopy(model.state_dict())
        # Fit the equivalent pre-tanh target to condition the known-field
        # regression; the architecture and its exact right boundary stay intact.
        for stage in range(8):
            use_head_loss=refinement_best<.01
            opt2=torch.optim.LBFGS(model.parameters(),lr=1.,max_iter=2500,history_size=60,line_search_fn='strong_wolfe',tolerance_grad=1e-10,tolerance_change=1e-12)
            def closure():
                opt2.zero_grad(set_to_none=True)
                error=(model(xd,zd)-yd) if use_head_loss else (model.net(inputs_net)-target_net)
                loss=(1e4 if use_head_loss else 1e6)*torch.mean(error**2);loss.backward();calls[0]+=1
                if calls[0]%500==0:
                    with torch.no_grad():err=float(abs(model(xd,zd)-yd).mean())
                    print(f'[INITIAL {label}] LBFGS evaluation={calls[0]} nodal_MAE={err:.6f} m',flush=True)
                return loss
            opt2.step(closure)
            with torch.no_grad():stage_mae=float(abs(model(xd,zd)-yd).mean())
            if stage_mae<refinement_best:
                refinement_best=stage_mae;refinement_state=copy.deepcopy(model.state_dict())
            else:model.load_state_dict(refinement_state)
            progress.parent.mkdir(parents=True,exist_ok=True)
            torch.save({'model_state':refinement_state,'reference_sha256':base.sha(DATA/'references'/group/'drawdown_2p7.npz'),'nodal_MAE_m':refinement_best},progress)
            print(f'[INITIAL {label}] refinement stage={stage+1} MAE={stage_mae:.6f} m, best={refinement_best:.6f}',flush=True)
            if refinement_best<.00495:break
        model.load_state_dict(refinement_state)
        model.float()
    with torch.no_grad():nodal=float(abs(model(x,z)-y).mean())
    xs=np.unique(data['x']);pp=[]
    for xp in xs:
        ids=np.where(data['x']==xp)[0];ids=ids[np.argsort(data['z'][ids])];pp.append(data['psi'][0,ids])
    interp=RegularGridInterpolator((xs,np.linspace(0,1,41)),np.array(pp))
    rng=np.random.default_rng(2025);xc=rng.uniform(0,400,6000);eta=rng.uniform(0,1,6000)
    bed=120+math.tan(math.radians(2.3))*xc;zc=bed+eta*(220-bed);yc=interp(np.column_stack([xc,eta]))
    with torch.no_grad():interior=float(abs(model(tensor(xc,m.device),tensor(zc,m.device))-tensor(yc,m.device)).mean())
    info={'case':label,'status':'PASS' if nodal<.005 and interior<.01 else 'FAILED','nodal_MAE_m':nodal,
          'independent_interpolation_points_MAE_m':interior,'nodes':6601,'interior_check_points':6000,
          'source':'Own GeoStudio steady solution under unchanged original boundary conditions','initial_node_file':str(initial_path),
          'initialization_only':initializer,'transient_test_data_used':False,'adam_steps':epoch,'seconds':time.monotonic()-started}
    dest.parent.mkdir(parents=True,exist_ok=True)
    if info['status']!='PASS':base.save(report.with_name('failed_fit.json'),info);raise RuntimeError(info)
    torch.save({'model_state':model.state_dict(),'case':label,'source_reference_sha256':base.sha(DATA/'references'/group/'drawdown_2p7.npz')},dest)
    info['sha256']=base.sha(dest);base.save(report,info);print('[INITIAL PASS]',info,flush=True)

def make_source(label):
    group,cv=CASES_HIC[label]
    output=ROOT/'sources'/label/'hic.py'
    if output.is_file():
        return output
    source=BASE_MODEL.read_text(encoding='utf-8-sig')
    initial=ROOT/'initial_models'/label/'steady_initial.pt'
    assert initial.exists()
    source=re.sub(r'^STEADY_CKPT_PATH = .*$', lambda _: 'STEADY_CKPT_PATH = '+repr(str(initial)),source,count=1,flags=re.M)
    source=source.replace('KPA_PER_M = 9.80665','KPA_PER_M = 9.807')
    old='def K_from_table(psi: torch.Tensor) -> torch.Tensor:\n    return vg_K_mualem(psi)'
    field=json.loads((ROOT/'protocol/spatial_field.json').read_text(encoding='utf-8'))
    p=field['levels'][str(cv)]
    new=f'''# Known prescribed Ks(x,z); its spatial derivatives remain in autograd.
_SPATIAL_WAVES = torch.tensor({field['wave_vectors']!r},dtype=torch.float32,device=device)
_SPATIAL_PHASES = torch.tensor({field['phases']!r},dtype=torch.float32,device=device)
def spatial_Ks_factor(x, z):
    if {cv!r} == 0.0:
        return torch.ones_like(x)
    waves = _SPATIAL_WAVES.to(dtype=x.dtype)
    phases = _SPATIAL_PHASES.to(dtype=x.dtype)
    g = torch.cos(torch.cat([x,z],dim=1) @ waves.T + phases).sum(dim=1,keepdim=True)*math.sqrt(2.0/64.0)
    g = (g-{field['g_mean']!r})/{field['g_std']!r}
    return torch.exp({p['sigma']!r}*g)/{p['normalization']!r}

def K_from_table(psi: torch.Tensor, x: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    return spatial_Ks_factor(x,z)*vg_K_mualem(psi)'''
    assert old in source;source=source.replace(old,new,1)
    assert source.count('K_from_table(psi)')==4
    source=source.replace('K_from_table(psi)','K_from_table(psi, x, z)')
    for letter in 'LRTB':source=source.replace(f'K_from_table(psi{letter})',f'K_from_table(psi{letter}, x{letter}, z{letter})')
    source=source.replace('K_from_table(psi.detach())','K_from_table(psi.detach(), xg, zg)')
    tree=ast.parse(source)
    calls=[n for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=='K_from_table']
    assert len(calls)==9 and all(len(n.args)==3 for n in calls)
    # Do not include the original stand-alone output/export entry point.
    main=next(n for n in tree.body if isinstance(n,ast.If) and '__name__' in ast.unparse(n.test))
    source='\n'.join(source.splitlines()[:main.lineno-1])+'\n'
    output.parent.mkdir(parents=True,exist_ok=True)
    if output.exists():assert output.read_text(encoding='utf-8')==source
    else:output.write_text(source,encoding='utf-8')
    base.save(output.with_name('source_changes.json'),{'parent':str(BASE_MODEL),'parent_sha256':base.sha(BASE_MODEL),'sha256':base.sha(output),
              'changes':['Known smooth spatial Ks multiplier added to PDE and every conductivity/flux call; gradient is retained',
                         'Case-specific fitted steady initial field','Water-pressure conversion 9.807 kPa/m matches native GeoStudio',
                         'Original standalone I/O entry point omitted'],
              'unchanged':['Network architecture','alpha=0.12 normalized-time gate','Complete left seepage-face complementarity residual',
                           'Training schedules, sparse-data policy, RAR and ReLoBRaLo','theta_r=0.08'],
              'constitutive_note':'GeoStudio uses analytical VG-Mualem; HIC retains its original smooth saturation transition.'})
    return output

def smoke_physics(m,label):
    from review11_heterogeneous import spatial_factor
    field=json.loads((ROOT/'protocol/spatial_field.json').read_text(encoding='utf-8'));cv=CASES_HIC[label][1]
    rng=np.random.default_rng(123);xx=rng.uniform(1,399,100);zz=rng.uniform(145,219,100);xy=np.column_stack([xx,zz])
    x=torch.tensor(xx[:,None],dtype=torch.float64,device=m.device,requires_grad=True)
    z=torch.tensor(zz[:,None],dtype=torch.float64,device=m.device,requires_grad=True)
    factor=m.spatial_Ks_factor(x,z);expected=spatial_factor(xy,field,cv)
    relative=float(np.max(abs(factor.detach().cpu().numpy().ravel()/expected-1)));assert relative<1e-5
    grad_err=0.
    if cv:
        dx,dz=torch.autograd.grad(factor.sum(),(x,z),create_graph=False)
        w=np.array(field['wave_vectors']);ph=np.array(field['phases']);p=field['levels'][str(cv)]
        dg=-(np.sin(xy@w.T+ph)@w)*math.sqrt(2/64)/field['g_std']
        analytic=expected[:,None]*p['sigma']*dg
        calculated=np.column_stack([dx.detach().cpu().numpy().ravel(),dz.detach().cpu().numpy().ravel()])
        grad_err=float(np.max(abs(calculated-analytic)));assert grad_err<1e-5
    class Manufactured(torch.nn.Module):
        def forward(self,x,z,t,v):return 170+.05*x-z+.1*t+0*v
    model=Manufactured();t=torch.full_like(x,5.,requires_grad=True);v=torch.full_like(x,-2.7)
    residual=m.pde_residual(model,x,z,t,v).detach()
    h=1e-3
    def flux(xp,zp):
        psi=model(xp,zp,t,v);return -m.K_from_table(psi,xp,zp)*.05
    finite_difference=(flux(x+h,z)-flux(x-h,z))/(2*h)
    independent=m.vg_storage_M(model(x,z,t,v))*.1+finite_difference
    pde_err=float(abs(residual-independent).max().detach());assert pde_err<1e-6
    result={'status':'PASS','spatial_factor_relative_error':relative,'analytic_spatial_gradient_error':grad_err,
            'manufactured_field_flux_difference_residual_error':pde_err,'all_conductivity_calls_receive_coordinates':True}
    base.save(OUTPUT/'diagnostics'/label/'physics.json',result);print('[PHYSICS PASS]',label,result,flush=True)

def evaluate(m,model,label,dest):
    group,cv=CASES_HIC[label];data=np.load(DATA/'references'/group/'drawdown_2p7.npz');grid,elements=mesh_index()
    days=data['day'];predictions=[];daily=[];model.eval()
    x,z=tensor(data['x'],m.device),tensor(data['z'],m.device)
    for day,truth in zip(days,data['psi']):
        with torch.no_grad():
            pred=model(x,z,torch.full_like(x,float(day)),torch.full_like(x,-2.7)).cpu().numpy().ravel()
        assert np.isfinite(pred).all()
        xp,zp=column_line(grid,pred);_,zr=column_line(grid,truth)
        daily.append({'day':int(day),'pressure_head_MAE_m':float(abs(pred-truth).mean()),'phreatic_elevation_MAE_m':float(abs(zp-zr).mean())})
        predictions.append(pred)
    np.savez_compressed(dest/'test_2p7_predictions.npz',day=days,node_id=data['node_id'],x=data['x'],z=data['z'],psi=np.array(predictions),reference_psi=data['psi'])
    metrics={'case':label,'CV':cv,'test_rate_m_d':2.7,'test_days':'1-11','theta_r':.08,'nodes':6601,'phreatic_columns':161,
             'pressure_head_MAE_all_transient_days_m':float(np.mean([r['pressure_head_MAE_m'] for r in daily[1:]])),
             'phreatic_elevation_MAE_all_transient_days_m':float(np.mean([r['phreatic_elevation_MAE_m'] for r in daily[1:]])),
             'day11':daily[-1],'initial':daily[0],'daily':daily,
             'line_definition':'Uppermost zero crossing of pressure head, with identical Q1 interpolation on 161 original mesh columns',
             'test_used_for_training_or_selection':False}
    base.save(dest/'test_metrics.json',metrics);return metrics

def worker(label,smoke=False):
    gate();bundle=torch.load(DATA/'data_cache'/(label+'.pt'),map_location='cpu',weights_only=False)
    assert bundle['case']==label and bundle['group']==CASES_HIC[label][0]
    for item in bundle['sources']:
        reference = DATA / 'references' / bundle['group'] / Path(item['path'].replace('\\', '/')).name
        assert base.sha(reference) == item['sha256']
    fit_initial(label);source=make_source(label);m=import_file(source,'review11_'+label)
    smoke_physics(m,label)
    seed_all();m.T_MAX=30.
    dest=OUTPUT/('smoke' if smoke else 'runs')/label
    if (dest/'completed.json').exists():return
    if (dest/'checkpoints/best_route1.pt').exists():raise RuntimeError('Existing incomplete run retained; refusing to overwrite '+str(dest))
    dest.mkdir(parents=True,exist_ok=True);kw=copy.deepcopy(bundle['kwargs']);kw['ckpt_dir']=str(dest/'checkpoints')
    if smoke:kw.update(epochs=2,n_pde=128,n_bc=64,best_eval_every=1,use_rar=False,
                       t_cap_ramp_epochs=1,data_delay_epochs=0,data_ramp_epochs=1,seep_delay_epochs=0,seep_ramp_epochs=1)
    kw['preloaded_field_cache']=copy.deepcopy(bundle['kwargs']['preloaded_field_cache'])
    assert kw['epochs']==(2 if smoke else 30000)
    base.save(dest/'run_manifest.json',{'case':label,'started_at':base.now(),'pid':os.getpid(),'source_sha256':base.sha(source),
              'data_sha256':base.sha(DATA/'data_cache'/(label+'.pt')),'initial_sha256':base.sha(Path(m.STEADY_CKPT_PATH)),
              'seed':2025,'epochs':kw['epochs'],'theta_r':.08,'test_rate':2.7,'test_labels_used':False})
    started=time.monotonic();model,_=m.train_spacetime_causal(**kw)
    best=dest/'checkpoints/best_route1.pt';checkpoint=torch.load(best,map_location=m.device,weights_only=False)
    model.load_state_dict(checkpoint['model_state']);model.eval()
    # Smoke tests do not inspect the unseen transient test data.
    results=None if smoke else evaluate(m,model,label,dest)
    base.save(dest/'completed.json',{'case':label,'status':'SMOKE_PASS' if smoke else 'COMPLETE','finished_at':base.now(),
              'seconds':time.monotonic()-started,'selected_epoch':checkpoint.get('epoch'),
              'best_checkpoint_sha256':base.sha(best),'test_metrics':results})
    print('[COMPLETED]',label,'smoke' if smoke else 'full',flush=True)

def batch():
    prepare()
    for label in CASES_HIC:
        worker(label)


if __name__=='__main__':
    torch.set_num_threads(4)
    ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['prepare','batch','smoke','worker','gate']);ap.add_argument('case',nargs='?',choices=list(CASES_HIC));args=ap.parse_args()
    if args.mode=='prepare':prepare()
    elif args.mode=='gate':gate()
    elif args.mode=='batch':batch()
    else:
        assert args.case is not None;worker(args.case,smoke=args.mode=='smoke')
