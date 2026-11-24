"""Read solved fields and audit GeoStudio inputs; never solve/train or change references."""
from pathlib import Path
import hashlib,json,sys
import numpy as np
import pandas as pd
from lxml import etree

sys.stdout.reconfigure(encoding='utf-8')
OUT=Path(__file__).resolve().parent
PROJECT=OUT.parent
SUBMISSION=PROJECT.parent
GEOROOT=SUBMISSION/'预测结果时间'/'GeoStudio批量结果_30m_40工况'
REFERENCE=PROJECT/'独立核验_20261110'/'aligned_fields_with_pinn.json'
PREVIOUS=PROJECT/'boundary_recheck_20261110'/'selected_six_cases'
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def write(name,obj):
    (OUT/name).write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def grid_key(x,z):
    i=np.rint(np.asarray(x)/2.5).astype(int)
    bed=120+16.06566*i/160
    j=np.rint(40*(np.asarray(z)-bed)/(220-bed)).astype(int)
    return list(zip(i.tolist(),j.tolist()))
def sort_frame(a):
    a=a.copy();a['key']=grid_key(a.x_m,a.z_m)
    a=a.sort_values('key').reset_index(drop=True)
    assert a.key.tolist()==[(i,j) for i in range(161) for j in range(41)]
    return a
def read_comsol(path,steady=False):
    a=pd.read_csv(path,comment='%',header=None)
    a.columns=(['x_m','z_m','psi','H','qx_m_d','qz_m_d'] if steady else
               ['x_m','z_m','day','psi','H','own_initial_psi','qx_m_d','qz_m_d'])
    assert np.isfinite(a.to_numpy()).all()
    return sort_frame(a)
def phreatic(z,p):
    z=np.asarray(z).reshape(161,41);p=np.asarray(p).copy().reshape(161,41)
    p[np.abs(p)<1e-6]=0
    line=[];multiple=[]
    for i in range(161):
        crossings=[]
        for j in range(40):
            if p[i,j]>=0 and p[i,j+1]<0:
                crossings.append(float(z[i,j]+p[i,j]/(p[i,j]-p[i,j+1])*(z[i,j+1]-z[i,j])))
        assert crossings,f'No phreatic intersection at x={i*2.5}'
        line.append(crossings[0])
        if len(crossings)>1:multiple.append({'x_m':i*2.5,'intersections_m':crossings})
    return np.array(line),multiple
def metrics(a,b):
    diff=np.asarray(a)-np.asarray(b)
    assert np.isfinite(diff).all()
    return {'n':len(diff),'mae_m':float(np.mean(abs(diff))),
            'rmse_m':float(np.sqrt(np.mean(diff**2))),
            'max_abs_m_internal_audit':float(np.max(abs(diff))),'bias_m':float(np.mean(diff))}

settings=[];steady=[];transient=[];reference_hash=sha(REFERENCE)
for direction,name in [('rise','上升'),('fall','下降')]:
    xml=GEOROOT/name/(direction+'.xml');r=etree.parse(str(xml)).getroot()
    ctx=r.find('Contexts/Context[AnalysisID="1"]')
    assert r.find('Analyses/Analysis[ID="1"]/Method').text=='SteadyState'
    bcs={b.get('ID'):dict(b.attrib) for b in r.findall('BCs/BC')}
    points={p.get('ID'):[float(p.get('X')),float(p.get('Y'))] for p in r.findall('GeometryItems/Points/Point')}
    lines={p.findtext('ID'):[points[p.findtext('PointID1')],points[p.findtext('PointID2')]] for p in r.findall('GeometryItems/Lines/Lines')}
    assigned={p.get('ID').split('-')[1]:p.get('Entry') for p in ctx.findall('GeometryUsesHydraulicBCs/GeometryUsesHydraulicBC')}
    assert assigned=={'1':'9','3':'9','2':'10','4':'11'}
    left,right=(145,157) if direction=='rise' else (175,195)
    assert f'Value={left},BType=Head (H),Review=false' in bcs['10']['Hydraulic']
    assert f'Value={right},BType=Head (H),Review=false' in bcs['11']['Hydraulic']
    assert 'Value=0,BType=Total Flux (Q),Review=false' in bcs['9']['Hydraulic']
    material_id=ctx.find('RegionUsesMaterials/RegionUsesMaterial').get('UsesID')
    material=r.find(f'Materials/Material[ID="{material_id}"]')
    assert material.findtext('SeepModel')=='SatUnsat'
    assert material.find('Hydraulic').attrib=={'KFnNum':'1','VolWCFnNum':'1'}
    wc=r.findtext('Functions/Material/Hydraulic/VolWCFns/VolWCFn/Function')
    assert 'Mv=0,SatWC=0.45,ResWC=0.08,A=10,N=2' in wc
    kp=r.findall('Functions/Material/Hydraulic/KFns/KFn/Points/Point')
    kt=np.array([(float(p.get('X')),float(p.get('Y'))) for p in kp if p.get('X')])
    kin=np.loadtxt(PROJECT/'输入数据'/'geostudio_K_curve_log.txt')
    assert kt.shape==(20,2) and np.max(abs(np.log(kt)-kin))<1e-12
    active={int(n) for e in r.findall('MeshItems/Elements/Element') for n in e.get('Node').split(',')}
    if not active:
        active={int(n) for e in r.find('MeshItems/Elements') for n in e.get('Node').split(',')}
    nodes=pd.DataFrame([{'node':int(n.get('ID')),'x_m':float(n.get('X')),'z_m':float(n.get('Y'))}
                       for n in r.find('MeshItems/Nodes') if int(n.get('ID')) in active])
    assert len(active)==6601 and len(r.find('MeshItems/Elements'))==6400
    nodes=sort_frame(nodes)
    initial_folder='稳态' if direction=='rise' else 'SEEP&3W分析'
    geo_path=GEOROOT/name/initial_folder/'001'/'node.csv'
    gs=pd.read_csv(geo_path).set_index('Node').loc[nodes.node]
    geo=gs.TotalHead.to_numpy()-nodes.z_m.to_numpy()
    c=read_comsol(OUT/(direction+'_steady_nodes.csv'),True)
    assert np.max(abs(c[['x_m','z_m']].to_numpy()-nodes[['x_m','z_m']].to_numpy()))<1e-6
    oldinit=np.loadtxt(PROJECT/'输入数据'/f'day0_{direction}_6601_exact.txt')
    old=pd.DataFrame(oldinit,columns=['x_m','z_m','psi']);old=sort_frame(old)
    assert np.max(abs(old.psi.to_numpy()-geo))<1e-6
    pg,mg=phreatic(nodes.z_m,geo);pc,mc=phreatic(nodes.z_m,c.psi)
    aligned=pd.DataFrame({'x_m':nodes.x_m,'z_m':nodes.z_m,'GeoStudio_pressure_head_m':geo,
                          'COMSOL_independent_pressure_head_m':c.psi,'difference_m':c.psi-geo})
    aligned.to_csv(OUT/f'{direction}_steady_aligned.csv',index=False,encoding='utf-8-sig',float_format='%.12g')
    pd.DataFrame({'x_m':np.arange(161)*2.5,'GeoStudio_z_m':pg,'COMSOL_independent_z_m':pc}).to_csv(
        OUT/f'{direction}_steady_phreatic.csv',index=False,encoding='utf-8-sig',float_format='%.12g')
    steady.append({'direction':direction,'pressure_head':metrics(c.psi,geo),'phreatic_line':metrics(pc,pg),
                   'multiple_crossings_comsol':mc,'multiple_crossings_geo':mg,'geostudio_source':str(geo_path),
                   'geostudio_sha256':sha(geo_path),'comsol_model':str(OUT/f'COMSOL_{direction}_steady_solved.mph')})
    record={'direction':direction,'geostudio_xml':str(xml),'geostudio_xml_sha256':sha(xml),
            'initial_analysis_id':1,'geostudio_method':'SteadyState','initial_geometry_boundary_assignments':
            [{'line_id':lid,'points_m':lines[lid],'condition':bcs[bc]['Hydraulic']} for lid,bc in assigned.items()],
            'geometry_m':[[0,120],[400,136.06566],[400,220],[0,220]],'active_nodes':6601,'quad_elements':6400,
            'active_material':material_id,'water_content_function':wc,
            'conductivity_function':r.findtext('Functions/Material/Hydraulic/KFns/KFn/Function'),
            'conductivity_table_points_identical':True,'conductivity_suction_kPa_and_K_m_d':kt.tolist(),
            'left_head_m':left,'right_head_m':right,'top_bottom':'zero flux, no review',
            'COMSOL_initial_guess':'left_H0+(right_H-left_H0)*x/(400[m])-y',
            'COMSOL_initial_field_import_function_removed':True,'imported_day0_data_used_only_for_postsolve_crosscheck':True,
            'numerical_implementation_note':'Physical inputs matched. Software nonlinear tolerances and internal curve/assembly implementations are recorded separately; this is not a claim of bitwise-identical algorithms.'}
    params_path=OUT/f'{direction}_physical_inputs.csv'
    if params_path.exists():
        pv=pd.read_csv(params_path,comment='%',header=None).iloc[0].to_numpy()
        assert np.allclose(pv,[left,right,.58,.45,.08,10,2,.5,1000,.001],rtol=1e-12,atol=1e-12)
        ke=pd.read_csv(OUT/f'{direction}_embedded_conductivity.csv',comment='%',header=None).to_numpy()
        assert np.max(abs(ke/kt-1))<1e-10
        elem=pd.read_csv(OUT/f'{direction}_mesh_quad_connectivity.csv',comment='%',header=None).to_numpy().astype(int)
        verts=pd.read_csv(OUT/f'{direction}_steady_nodes.csv',comment='%',header=None).to_numpy()[:,:2]
        assert elem.min()==0 and elem.max()==6600
        ckeys=grid_key(verts[:,0],verts[:,1]);gkeys=dict(zip(nodes.node,nodes.key))
        ccells={tuple(sorted(ckeys[i] for i in row)) for row in elem}
        gcells={tuple(sorted(gkeys[int(i)] for i in e.get('Node').split(','))) for e in r.find('MeshItems/Elements')}
        assert ccells==gcells and len(ccells)==6400
        record.update(physical_inputs_read_back_from_saved_COMSOL_model=pv.tolist(),
                      embedded_COMSOL_conductivity_table_matches_GeoStudio=True,
                      actual_6400_cell_connectivity_matches_GeoStudio=True)
    settings.append(record)
write('settings_audit.json',settings)

references=json.loads(REFERENCE.read_text(encoding='utf-8'))
for ref in references:
    d=ref['direction'];rate=ref['rate_m_d'];day=ref['day'];stem=f'{d}_{rate:.1f}'.replace('.','p')
    path=OUT/(stem+'_final.csv')
    if not path.exists():continue
    a=read_comsol(path);a0=read_comsol(OUT/(stem+'_day0.csv'))
    assert np.max(abs(a.x_m-np.array(ref['x'])))<1e-7
    assert np.max(abs(a.z_m-np.array(ref['z'])))<1e-6
    assert np.all(a.day==day)
    c=a.psi.to_numpy();g=np.array(ref['geostudio_psi']);p=np.array(ref['pinn_psi'])
    previous=pd.read_csv(PREVIOUS/f'{stem}_aligned_pressure_heads.csv')['COMSOL_corrected_pressure_head_m'].to_numpy()
    pg,mg=phreatic(a.z_m,g);pc,mc=phreatic(a.z_m,c);pp,mp=phreatic(a.z_m,p);ps,ms=phreatic(a.z_m,previous)
    pd.DataFrame({'x_m':a.x_m,'z_m':a.z_m,'day':day,'GeoStudio_pressure_head_m':g,
                  'COMSOL_own_initial_pressure_head_m':c,'COMSOL_shared_initial_pressure_head_m':previous,
                  'HIC_iPINN_saved_pressure_head_m':p,'COMSOL_own_minus_GeoStudio_m':c-g,
                  'COMSOL_own_minus_shared_m':c-previous}).to_csv(OUT/f'{stem}_aligned.csv',index=False,encoding='utf-8-sig',float_format='%.12g')
    pd.DataFrame({'x_m':np.arange(161)*2.5,'GeoStudio_z_m':pg,'COMSOL_own_initial_z_m':pc,
                  'COMSOL_shared_initial_z_m':ps,'HIC_iPINN_saved_z_m':pp}).to_csv(
                      OUT/f'{stem}_phreatic.csv',index=False,encoding='utf-8-sig',float_format='%.12g')
    audit=pd.read_csv(OUT/(stem+'_audit.csv'),comment='%',header=None).iloc[0].to_list()
    transient.append({'direction':d,'rate_m_d':rate,'day':day,'nodes':6601,'phreatic_columns':161,
                      'COMSOL_GeoStudio_pressure':metrics(c,g),'COMSOL_GeoStudio_phreatic':metrics(pc,pg),
                      'HIC_iPINN_COMSOL_pressure':metrics(p,c),'HIC_iPINN_COMSOL_phreatic':metrics(pp,pc),
                      'own_vs_shared_initial_transient_pressure':metrics(c,previous),
                      'own_vs_shared_initial_transient_phreatic':metrics(pc,ps),
                      'day0_consistent_initialization_adjustment':metrics(a0.psi,a0.own_initial_psi),
                      'COMSOL_multiple_phreatic_crossings':mc,
                      'model_audit':dict(zip(['nodes','quads','output_times','initial_mean_adjustment_m','initial_max_adjustment_m',
                         'wet_head_max_error_after_day0_m','dry_positive_head_max_after_day0_m','dry_inward_flux_max_after_day0_m_d'],audit)),
                      'model':str(OUT/f'COMSOL_{stem}_own_initial_solved.mph'),
                      'geostudio_reference':ref['geostudio_file']})
assert sha(REFERENCE)==reference_hash
write('comparison_details.json',{'settings_audit':'settings_audit.json','reference_predictions_sha256':reference_hash,
                                'neural_network_retraining_or_new_predictions':False,'steady':steady,'transient':transient})
summary=[]
for s in steady:
    summary.append({'stage':'steady','direction':s['direction'],'rate_m_d':'','day':0,
                    'COMSOL_GeoStudio_pressure_MAE_m':s['pressure_head']['mae_m'],
                    'COMSOL_GeoStudio_phreatic_MAE_m':s['phreatic_line']['mae_m']})
for t in transient:
    summary.append({'stage':'transient','direction':t['direction'],'rate_m_d':t['rate_m_d'],'day':t['day'],
                    'COMSOL_GeoStudio_pressure_MAE_m':t['COMSOL_GeoStudio_pressure']['mae_m'],
                    'COMSOL_GeoStudio_phreatic_MAE_m':t['COMSOL_GeoStudio_phreatic']['mae_m'],
                    'HIC_iPINN_COMSOL_pressure_MAE_m':t['HIC_iPINN_COMSOL_pressure']['mae_m'],
                    'HIC_iPINN_COMSOL_phreatic_MAE_m':t['HIC_iPINN_COMSOL_phreatic']['mae_m'],
                    'own_vs_shared_transient_pressure_MAE_m':t['own_vs_shared_initial_transient_pressure']['mae_m'],
                    'own_vs_shared_transient_phreatic_MAE_m':t['own_vs_shared_initial_transient_phreatic']['mae_m']})
pd.DataFrame(summary).to_csv(OUT/'comparison_summary_MAE.csv',index=False,encoding='utf-8-sig',float_format='%.10g')
print(json.dumps({'settings_verified':len(settings),'completed_transient_cases':len(transient),'summary':summary},ensure_ascii=False,indent=2))
