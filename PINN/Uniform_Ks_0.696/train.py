"""Run the original HIC-iPINN programs with newly solved, isolated inputs."""
import argparse
import ast
import contextlib
import inspect
import json
import math
import os
import re
import shutil
import sys
import time
import types
from pathlib import Path

from experiment import ARCHIVED, BASE_KS, DIRECTIONS, NEW_KS, RATIO, ROOT, TRAIN, VALID, now, save_json, sha


def run_dir(direction):
    return ROOT/'runs'/direction


def prepare_source(direction):
    spec = DIRECTIONS[direction]
    dest = ROOT/'sources'/direction
    dest.mkdir(parents=True,exist_ok=True)
    audit = ARCHIVED/'provenance'/'original_audit'/(direction+'.json')
    if audit.is_file():
        shutil.copyfile(audit,dest/'baseline_method.json')
    assert (dest/'baseline_method.json').is_file()
    records = {}
    for stage in ('steady','transient'):
        archived = ROOT/'provenance'/direction/('original_'+stage+'.py')
        path = archived if archived.is_file() else spec[stage]
        if stage=='transient':
            assert sha(path)==spec['transient_sha']
        original = path.read_text(encoding='utf-8-sig')
        code, n = re.subn(r"""(['"]Ks['"]\s*:\s*)0\.58\b""", lambda m: m[1]+str(NEW_KS), original)
        assert n==1
        # Both transient programs carry this table. It is active in rise. In drawdown
        # the original K_from_table dispatcher calls analytical VG-Mualem instead.
        if stage=='transient':
            start = code.index('_GEO_K_TABLE_MPD = torch.tensor([')+len('_GEO_K_TABLE_MPD = torch.tensor([')
            end = code.index(']',start)
            raw = code[start:end]
            original_values = ast.literal_eval('['+raw+']')
            assert len(original_values)==94 and original_values[0]==BASE_KS
            scaled = re.sub(r'\d+(?:\.\d*)?(?:[eE][-+]?\d+)?',lambda m:format(float(m[0])*RATIO,'.17g'),raw)
            assert ast.literal_eval('['+scaled+']') == [float(v)*RATIO for v in original_values]
            code = code[:start]+scaled+code[end:]
        # Full function and class bodies, including derivatives, loss, BCs, sampling,
        # data selection, optimizer and checkpoint selection, must remain identical.
        def bodies(s):
            return {n.name:ast.dump(n,include_attributes=False) for n in ast.parse(s).body
                    if isinstance(n,(ast.ClassDef,ast.FunctionDef))}
        assert bodies(original)==bodies(code)
        target = dest/(stage+'.py')
        target.write_text(code,encoding='utf-8')
        item=dict(original_path=str(path),original_sha256=sha(path),new_sha256=sha(target),
                  function_and_class_bodies_identical=True)
        if stage=='transient' and direction=='drawdown':
            tr=ast.parse(code)
            f=next(n for n in tr.body if isinstance(n,ast.FunctionDef) and n.name=='loss_left_seepage_face')
            item['exposed_boundary']=ast.unparse(f)
            dispatch=next(n for n in tr.body if isinstance(n,ast.FunctionDef) and n.name=='K_from_table')
            assert 'vg_K_mualem' in ast.unparse(dispatch)
        records[stage]=item
    save_json(dest/'source_audit.json',records)


def load_program(path, name, steady_weight=None):
    tree = ast.parse(path.read_text(encoding='utf-8-sig'))
    if steady_weight is not None:
        assert steady_weight.is_file()
        assignments = [n for n in tree.body if isinstance(n,ast.Assign) and
                       any(isinstance(t,ast.Name) and t.id=='STEADY_CKPT_PATH' for t in n.targets)]
        assert len(assignments)==1
        assignments[0].value=ast.Constant(str(steady_weight))
    main=next(n for n in tree.body if isinstance(n,ast.If) and '__name__' in ast.unparse(n.test))
    module=types.ModuleType(name)
    module.__file__=str(path)
    sys.modules[name]=module
    exec(compile(ast.fix_missing_locations(tree),str(path),'exec'),module.__dict__)
    assert module.device.type=='cuda' and module.SEED==2025
    return module,main


def original_call(main,name):
    found=[n for n in ast.walk(main) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id==name]
    assert len(found)==1
    return found[0]


def arguments(call,module):
    return {k.arg:eval(compile(ast.Expression(k.value),module.__file__,'eval'),module.__dict__) for k in call.keywords}


class Progress:
    def __init__(self, dest, total):
        self.stream=sys.stdout
        self.dest=dest
        self.total=total
        self.buffer=''
        self.epoch=0

    def write(self,value):
        self.stream.write(value)
        self.stream.flush()
        self.buffer+=value
        while '\n' in self.buffer:
            line,self.buffer=self.buffer.split('\n',1)
            if '[FATAL]' in line:
                raise FloatingPointError(line)
            match=re.search(r'\bep\s*=?\s*(\d+)\s*/\s*(\d+).*?loss\s*=\s*([^ |]+)',line,re.I)
            if match:
                assert int(match[2])==self.total and math.isfinite(float(match[3])),line
                self.epoch=int(match[1])
                save_json(self.dest,dict(epoch=self.epoch,total=self.total,updated=now(),pid=os.getpid(),log=line))
        return len(value)

    def flush(self):
        self.stream.flush()


def wait_checked_references(direction):
    # All inputs are obtained from fresh native solves. Test labels are never passed
    # to either optimizer or to model selection.
    for _ in range(300):
        if all((ROOT/'geostudio'/d/'checked'/'v4p7.json').is_file() and
               len(list((ROOT/'geostudio'/d/'checked').glob('*.json')))==41 for d in DIRECTIONS):
            return
        time.sleep(5)
    raise TimeoutError(f'Waiting for complete SEEP/W results: {direction}')


def train(direction,stage):
    import numpy as np
    import torch
    work = run_dir(direction)
    work.mkdir(parents=True, exist_ok=True)
    os.chdir(work)
    torch.set_num_threads(4)
    source = ROOT/'sources'/direction/(stage+'.py')
    record=work/(stage+'_complete.json')
    if record.is_file():
        old=json.loads(record.read_text(encoding='utf-8'))
        assert sha(work/old['checkpoint'])==old['sha256']
        return
    wait_checked_references(direction)
    inputs = ROOT/'inputs'/direction
    day0=inputs/'steady.csv'
    steady_weight=work/'steady_initial.pt'
    module,main=load_program(source,'case_'+stage+'_'+direction,steady_weight if stage=='transient' else None)
    assert abs(float(module.VG['Ks'])-NEW_KS)<1e-12
    # The steady-state PDE has no storage term. Water-content endpoints belong
    # to the transient program and the SEEP/W retention function.
    if stage=='transient':
        assert module.VG['theta_s']==.45 and module.VG['theta_r']==.08
    method=json.loads((source.parent/'baseline_method.json').read_text(encoding='utf-8-sig'))
    info=dict(stage=stage,direction=direction,source_sha256=sha(source),started=now(),
              seed=int(module.SEED),gpu=torch.cuda.get_device_name(),pytorch=str(torch.__version__),cuda=torch.version.cuda)
    if stage=='steady':
        module.MY_CSV_DATA_PATH=str(day0)
        x,_,_=module.load_day0_full_field_data(str(day0))
        assert x is not None and len(x)==6601
        call=original_call(main,'train_steady_ic')
        kwargs=arguments(call,module)
        kwargs['ckpt_path']=str(steady_weight)
        fn=module.train_steady_ic
        checkpoint=steady_weight
        info.update(day0_sha256=sha(day0))
    else:
        assert (work/'steady_complete.json').is_file()
        ready=inputs/'data_ready.json'
        assert ready.is_file()
        call=original_call(main,'train_spacetime_causal')
        checkpoint=work/'checkpoints'/'best_route1.pt'
        relocate=dict(TRAIN_CASES_ROOT=str(inputs/'fields'),PHREATIC_ROOT_DIR=str(inputs/'lines'),
                      OUTPUT_ROOT_DIR=str(work),ckpt_dir=str(checkpoint.parent),figs_dir=str(work/'figures'),
                      manual_multi_v_paths={})
        for node in main.body:
            if node.lineno<=call.lineno<=node.end_lineno:
                break
            if isinstance(node,ast.Assign) and len(node.targets)==1 and isinstance(node.targets[0],ast.Name):
                name=node.targets[0].id
                if name in relocate:
                    module.__dict__[name]=relocate[name]
                    continue
            exec(compile(ast.Module([node],type_ignores=[]),str(source),'exec'),module.__dict__)
        kwargs=arguments(call,module)
        fn=module.train_spacetime_causal
        expected_train={DIRECTIONS[direction]['sign']*v/10 for v in TRAIN}
        expected_val={DIRECTIONS[direction]['sign']*v/10 for v in VALID}
        counts={}
        for key,expected in [('preloaded_field_cache',expected_train),('preloaded_phreatic_cache',expected_train),
                             ('preloaded_val_field_cache',expected_val)]:
            assert set(kwargs[key])==expected and all(kwargs[key][v] for v in expected),(key,kwargs[key].keys())
            counts[key]={str(v):len(cache) for v,cache in kwargs[key].items()}
        if direction=='rise':
            assert set(kwargs['preloaded_val_phreatic_cache'])==expected_val and all(kwargs['preloaded_val_phreatic_cache'].values())
        assert module.T_MAX==30 and kwargs['use_field_constraint'] and kwargs['use_data_constraint']
        effective={k:v.default for k,v in inspect.signature(fn).parameters.items() if v.default is not inspect.Parameter.empty}
        effective.update(kwargs)
        comparable={k:v for k,v in effective.items() if not k.startswith('preloaded_')}
        comparable['ckpt_dir']='<isolated seed output>'
        orig=method['effective_training_hyperparameters']
        if json.dumps(comparable,sort_keys=True)!=json.dumps(orig,sort_keys=True):
            diff={k:[orig.get(k),comparable.get(k)] for k in set(orig)|set(comparable)
                  if json.dumps(orig.get(k),sort_keys=True)!=json.dumps(comparable.get(k),sort_keys=True)}
            raise ValueError(f'Training settings differ from archived method: {diff}')
        info.update(tmax=module.T_MAX,steady_sha256=sha(steady_weight),dataset_sha256=sha(ready),
                    split_day_counts=counts,original_hyperparameters_verified=True)
    total=kwargs['epochs']
    assert total==(12000 if stage=='steady' else 30000)
    info['epochs']=total
    save_json(work/(stage+'_config.json'),info)
    start=time.perf_counter()
    progress=Progress(work/(stage+'_progress.json'),total)
    with contextlib.redirect_stdout(progress):
        model=fn(**kwargs)
    torch.cuda.synchronize()
    assert progress.epoch==total,(progress.epoch,total)
    ck=torch.load(checkpoint,map_location='cpu',weights_only=False)
    assert all(torch.isfinite(x).all() for x in ck['model_state'].values())
    if stage=='transient':
        model=model[0]
        info.update(best_epoch=int(ck['epoch']),validation_score=float(ck['score']))
    assert all(torch.equal(x.detach().cpu(),ck['model_state'][k]) for k,x in model.state_dict().items())
    if stage=='steady':
        x,z,y=module.load_day0_full_field_data(str(day0))
        with torch.no_grad():
            metric=module.loss_data_field(model,x,z,y)
        info['full_day0_rmse_m']=float(module.PSI_SCALE)*math.sqrt(max(0,float(metric)))
    save_json(record,dict(**info,finished=now(),train_seconds=time.perf_counter()-start,
                           checkpoint=str(checkpoint.relative_to(work)),sha256=sha(checkpoint)))
    print('Completed',stage,direction,flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('stage',choices=('prepare','steady','transient','both'))
    ap.add_argument('direction',choices=DIRECTIONS)
    args=ap.parse_args()
    if args.stage=='prepare':
        prepare_source(args.direction)
    elif args.stage=='both':
        train(args.direction,'steady')
        # An independent interpreter resets the Python, NumPy and CUDA RNGs exactly
        # as in the original two-stage execution.
        import subprocess
        subprocess.run([sys.executable,'-B','-u',str(Path(__file__)),'transient',args.direction],check=True)
    else:
        train(args.direction,args.stage)
