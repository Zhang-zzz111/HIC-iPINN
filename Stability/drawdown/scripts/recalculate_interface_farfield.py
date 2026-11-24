"""Recompute prescribed-plane FoS, keeping frozen hydraulic fields read-only."""
from pathlib import Path
from datetime import datetime, timezone
import copy, hashlib, json, math, shutil, subprocess, sys, zipfile
import xml.etree.ElementTree as ET
import numpy as np
import pandas as pd
from build_slope_background import build, OUT as SOURCE, GEO, elem

sys.stdout.reconfigure(encoding='utf-8')
OUT = SOURCE / 'revised_interface_farfield'
RUN = OUT / 'slopew'
SOLVER = Path(r'G:\Software\GEO-SLOPE\GeoStudio 8\Bin\GeoCmd.exe')
GAMMA, GW, BULK_PHI = 18.5, 9.807, 15.0
K0 = 1 - math.sin(math.radians(BULK_PHI))
# Values are chosen as idealized scenarios before the new results are computed.
# The reference retains the previous friction angle rather than fitting a FoS.
VARIANTS = [
    dict(key='reference', ci=0.0, delta=15.0, K=K0, status='reference: rough unbonded interface; far-field at-rest stress'),
    dict(key='delta_10', ci=0.0, delta=10.0, K=K0, status='interface-friction sensitivity only'),
    dict(key='delta_12p5', ci=0.0, delta=12.5, K=K0, status='interface-friction sensitivity only'),
    dict(key='K_0p5', ci=0.0, delta=15.0, K=0.5, status='lateral-stress sensitivity only; not a calibrated stress state'),
    dict(key='K_1p0', ci=0.0, delta=15.0, K=1.0, status='lateral-stress sensitivity only; not a calibrated stress state'),
    dict(key='ci_10', ci=10.0, delta=15.0, K=K0, status='interface-adhesion sensitivity only'),
    dict(key='boundary_only', ci=35.0, delta=15.0, K=K0, status='diagnostic: change lateral boundary only'),
    dict(key='previous', ci=35.0, delta=15.0, K=0.0, status='diagnostic: reproduce superseded free-water-face assumption'),
]

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def save(name, data):
    (OUT / name).write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')

def boundary_forces(level, K):
    zl, zr, top, hr = 120.0, 136.06566, 220.0, 195.0
    pl = 0.5 * GW * max(level-zl, 0)**2
    pr = 0.5 * GW * (hr-zr)**2
    # Effective vertical stress ignores suction above the water table.
    # Right total horizontal traction = K*sigma_v_effective + u_positive.
    def effective_horizontal(z):
        return K * (GAMMA*(top-z) - GW*max(hr-z, 0))
    force, moment = 0.0, 0.0
    for lo, hi in [(zr, hr), (hr, top)]:
        mid = (lo+hi)/2
        force += (hi-lo)*(effective_horizontal(lo)+effective_horizontal(hi))/2
        moment += (hi-lo)*(lo*effective_horizontal(lo)+4*mid*effective_horizontal(mid)+hi*effective_horizontal(hi))/6
    return dict(left_water_force_kN_m=pl, right_water_force_kN_m=pr,
                right_effective_earth_force_kN_m=force,
                right_total_force_kN_m=pr+force,
                prescribed_X_leftward_kN_m=pr+force-pl,
                left_water_centroid_z_m=zl+max(level-zl,0)/3,
                right_water_centroid_z_m=zr+(hr-zr)/3,
                right_earth_centroid_z_m=moment/force if force else (zr+top)/2)

def exact(p, field, idx, variant):
    x, z = p['x_m'][::41], p['z_m'][::41]
    h = p[field+'_pressure_head_m'][idx, ::41]
    a = np.arctan((z[-1]-z[0])/(x[-1]-x[0]))
    length = 400/np.cos(a)
    weight = GAMMA*400*(220-(z[0]+z[-1])/2)
    uplift = GW*np.trapezoid(h,x)/np.cos(a)
    b = boundary_forces(float(p['reservoir_level_m'][idx]), variant['K'])
    X = b['prescribed_X_leftward_kN_m']
    normal = weight*np.cos(a)-X*np.sin(a)
    driving = weight*np.sin(a)+X*np.cos(a)
    cohesion = variant['ci']*length
    friction = (normal-uplift)*np.tan(np.deg2rad(variant['delta']))
    return dict(FoS_exact_plane=float((cohesion+friction)/driving), W_kN_m=float(weight),
                U_kN_m=float(uplift), normal_effective_kN_m=float(normal-uplift),
                driving_force_kN_m=float(driving), cohesion_resistance_kN_m=float(cohesion),
                friction_resistance_kN_m=float(friction), basal_head_min_m=float(h.min()), **b)

def add_point(entry, x, z, fx, fy):
    points=entry.find('DataPoints'); number=len(points)+1
    elem(points,'DataPoint',Number=str(number),X=f'{x:.12g}',Y=f'{z:.12g}')
    points.set('Len',str(number))
    loads=entry.find('LineLoadPoints')
    if loads is None: loads=elem(entry,'LineLoadPoints',Len='0')
    load=elem(loads,'LineLoadPoint',ID=str(number))
    elem(load,'LineLoad',Value=f'{np.hypot(fx,fy):.14g}',Direction=f'{np.rad2deg(np.arctan2(fy,fx))%360:.14g}')
    loads.set('Len',str(len(loads)))

def main():
    OUT.mkdir(exist_ok=True); RUN.mkdir(exist_ok=True)
    original_audit=json.loads((SOURCE/'input_audit.json').read_text(encoding='utf-8'))
    manifest=json.loads((SOURCE/'snapshot_manifest.json').read_text(encoding='utf-8'))
    original_hashes=dict(original_audit['source_hashes'])
    for e in original_audit['cases']:
        original_hashes[e['paired_input']]=e['sha256']
    for e in manifest:
        original_hashes[e['GeoStudio_node_file']]=e['GeoStudio_node_sha256']
    for p,h in original_hashes.items(): assert sha(p)==h,p
    r=ET.parse(GEO).getroot()
    wc=r.find('Functions/Material/Hydraulic/VolWCFns/VolWCFn/Function').text
    assert 'ResWC=0.08' in wc
    protocol={
        'declared_before_recalculation_UTC':datetime.now(timezone.utc).isoformat(),
        'purpose':'Compare downstream fixed-interface FoS obtained from frozen GeoStudio and HIC-iPINN pressure heads under identical idealized mechanical assumptions.',
        'reference_interface':{'adhesion_kPa':0,'friction_angle_deg':15,'interpretation':'Unbonded, rough contact. Zero adhesion is an assumption, not established by the hydraulic model. Friction angle is retained from the earlier literature-based bulk-soil reference as a rough-interface limiting assumption.'},
        'bulk_reference':{'unit_weight_kN_m3':GAMMA,'friction_angle_deg':BULK_PHI,'cohesion_kPa':35,'note':'Bulk cohesion is not assigned to the contact; bulk friction is used only for K0.'},
        'right_boundary':{'type':'far-field soil cut','effective_lateral_stress':'K0*(gamma*(220-z)-gamma_w*max(195-z,0))','total_lateral_stress':'effective_lateral_stress + gamma_w*max(195-z,0)','K0':K0,'assumption':'Normally consolidated at-rest reference, OCR=1, horizontal equivalent ground surface, no shear traction on the right vertical cut.'},
        'left_boundary':'Reservoir hydrostatic traction below the prescribed reservoir level; exposed segment has no exterior water pressure.',
        'upper_boundary':'Equivalent flat-topped block at z=220 m, no additional overburden/surcharge. The original manuscript figure shows a hydraulic truncation, not a fully specified mechanical ground surface. Its omitted overburden cannot be recovered from the existing hydraulic inputs.',
        'basal_interface':'Original line (0,120) to (400,136.06566) m; 2.3 degrees; no slip-surface search.',
        'hydraulic_invariants':{'active_function':wc,'Ksat_m_d':0.58,'original_fields_recomputed':False,'paired_nodes':6601,'original_quadrilaterals':6400,'basal_nodes':161},
        'water_unit_weight_kN_m3':GW,
        'stability_method':'Actual SLOPE/W 8.15.1.11236, simplified Janbu, uniform prescribed planar interface; independent original-geometry force-balance check.',
        'boundary_resultants':'Automatic exterior water loads corrected separately at left/right to the prescribed reservoir and far-field pore-water resultants. The effective earth-pressure resultant is added separately. Internal basal pore pressure is retained unchanged.',
        'load_application':'Horizontal resultants applied 1.25 m inside the lateral cut at their physical centroid elevations. Moving a horizontal force horizontally does not alter its moment. Tiny vertical numerical ponding components are removed. No stability parameter is fitted to a FoS.',
        'geometric_regularization_m':0.0001,
        'sensitivity_scope':'Endpoints only; all variants are assumptions/scenarios, not confidence limits. Reference computed at every existing time snapshot.',
        'variants':VARIANTS,
        'sources':[
          {'url':'https://www.mdpi.com/2073-4441/15/9/1745','role':'Feng et al. (2023), Table 1 silty-clay bulk reference gamma=18.5, c=35, phi=15. Does not measure the present interface.'},
          {'url':'https://www.mdpi.com/2076-3417/14/11/4631','role':'Zangerl et al. (2024), Section 4.2, c=0 used for idealized pre-existing shear zones. Supports a modelling scenario, not identification of our interface strength.'},
          {'url':'https://www.fhwa.dot.gov/engineering/geotech/pubs/010943.pdf','role':'FHWA GEC6, Section 6.3.2.2, Eq 6-4: K0=(1-sin(phi))*OCR**sin(phi); OCR=1 reference used here.'},
          {'url':'https://files.seequent.com/PDFs/Geostudio-Stability%20Modeling-Oct2022.pdf','role':'SLOPE/W force-equilibrium formulation and planar slip surface discussion.'}],
        'scope_limit':'Conditional factor of safety of the specified plane in an idealized mechanical block; not a measured/site-calibrated absolute safety value, a critical-surface search, or a coupled deformation/failure result.'}
    save('calculation_protocol.json',protocol)
    save('frozen_input_hashes.json',original_hashes)
    print('Protocol fixed; theta_r=0.08 and all original hydraulic hashes verified.',flush=True)
    batch=None; cases=[]
    for vi,v in enumerate(VARIANTS):
        for rate in [0.8,2.7,4.7]:
            p=np.load(SOURCE/f'paired_hydraulic_inputs/drawdown_{str(rate).replace(".","p")}_paired.npz')
            indices=range(len(p['day'])) if vi==0 else [len(p['day'])-1]
            for idx in indices:
                day=int(p['day'][idx])
                for field in ['GeoStudio','HIC_iPINN']:
                    ident=len(cases)+1
                    name=f'V{vi}_D{str(rate).replace(".","p")}_day{day:02d}_{field}'
                    t=build(RUN/'assembly_scratch.xml',dry=False,rate=rate,day=day,field=field,name=name)
                    if batch is None:
                        batch=copy.deepcopy(t)
                        for tag in ['Analyses','Contexts','SlopeItems','WaterItems']: batch.find(tag).clear()
                        template=copy.deepcopy(batch.find('Materials')[2])
                        mats=batch.find('Materials');mats.clear()
                        for vj,vv in enumerate(VARIANTS):
                            m=copy.deepcopy(template);m.find('ID').text=str(1+vj)
                            m.find('Name').text=vv['key']+'_interface_equivalent'
                            m.find('StressStrain/CohesionPrime').text=str(vv['ci'])
                            m.find('StressStrain/PhiPrime').text=str(vv['delta'])
                            mats.append(m)
                        mats.set('Len',str(len(mats)))
                        batch.find('FileInfo').set('Title','Reviewer 12 - fixed interface and far-field soil traction')
                    for tag,idtag in [('Analyses','ID'),('Contexts','AnalysisID'),('SlopeItems','AnalysisID'),('WaterItems','AnalysisID')]:
                        n=copy.deepcopy(t.find(tag)[0]); n.find(idtag).text=str(ident)
                        if tag=='Contexts':n.find('RegionUsesMaterials/RegionUsesMaterial').set('UsesID',str(1+vi))
                        if tag=='SlopeItems':n.find('Entry/MaterialUsesPiezs/MaterialUsesPiez').set('ID',str(1+vi))
                        batch.find(tag).append(n)
                    cases.append(dict(analysis_id=ident,name=name,variant=v['key'],material_id=1+vi,
                        interface_adhesion_kPa=v['ci'],interface_friction_deg=v['delta'],right_K=v['K'],
                        rate_m_d=rate,day=day,field=field,reservoir_level_m=float(p['reservoir_level_m'][idx]),**exact(p,field,idx,v)))
    for tag in ['Analyses','Contexts','SlopeItems','WaterItems']:batch.find(tag).set('Len',str(len(cases)))
    model=RUN/'revised_interface_farfield.xml'
    def write_model():
        ET.indent(batch,space='  ');ET.ElementTree(batch).write(model,encoding='utf-8',xml_declaration=True)
    def solve(log):
        r=subprocess.run([str(SOLVER),str(model),'/solve'],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,creationflags=0x08000000)
        (RUN/log).write_bytes(r.stdout)
        return r.returncode
    write_model();save('analysis_manifest.json',cases)
    print(f'Running {len(cases)} SLOPE/W cases in the background.',flush=True)
    solve('automatic_ponding_diagnostic.log')
    loads=[]
    for case in cases:
        s=pd.read_csv(RUN/case['name']/'001/slice_1.csv')
        left=s[s.X<200];right=s[s.X>=200]
        entry=batch.find('SlopeItems')[case['analysis_id']-1].find('Entry')
        lx=-case['left_water_force_kN_m']-float(left.XSurchargeForce.sum());ly=-float(left.YSurchargeForce.sum())
        rx=case['right_water_force_kN_m']-float(right.XSurchargeForce.sum());ry=-float(right.YSurchargeForce.sum())
        add_point(entry,1.25,case['left_water_centroid_z_m'],lx,ly)
        add_point(entry,398.75,case['right_water_centroid_z_m'],rx,ry)
        add_point(entry,398.75,case['right_earth_centroid_z_m'],case['right_effective_earth_force_kN_m'],0)
        loads.append(dict(analysis=case['name'],left_water_correction_X=lx,left_water_correction_Y=ly,
                          right_water_correction_X=rx,right_water_correction_Y=ry,
                          added_effective_earth_force_kN_m=case['right_effective_earth_force_kN_m']))
    save('prescribed_boundary_loads.json',loads)
    write_model();print('Applying prescribed left/right water forces and right effective earth force.',flush=True)
    code=solve('solver_console.log')
    results=[]
    for case in cases:
        folder=RUN/case['name']/'001'
        f=pd.read_csv(folder/'slip_surface.csv');s=pd.read_csv(folder/'slice_1.csv')
        fos=float(f.SlipFOS.iloc[0]);assert 0<fos<100,(case['name'],fos)
        p=np.load(SOURCE/f'paired_hydraulic_inputs/drawdown_{str(case["rate_m_d"]).replace(".","p")}_paired.npz')
        idx=int(np.flatnonzero(p['day']==case['day'])[0]);h=p[case['field']+'_pressure_head_m'][idx,::41]
        pwp_error=float(abs(s.PoreWaterPressure-GW*np.interp(s.X,p['x_m'][::41],h)).max())
        assert pwp_error<.001,(case['name'],pwp_error)
        extx=float((s.XSurchargeForce+s.XPointForce).sum());exty=float((s.YSurchargeForce+s.YPointForce).sum())
        assert abs(extx-case['prescribed_X_leftward_kN_m'])<.02,(case['name'],extx,case['prescribed_X_leftward_kN_m'])
        assert abs(exty)<1e-6,(case['name'],exty)
        err=abs(fos-case['FoS_exact_plane']);assert err<2e-5,(case['name'],fos,case['FoS_exact_plane'],err)
        assert np.isfinite(s.NormalEffectiveStress).all() and (s.NormalEffectiveStress>0).all()
        assert np.isclose(s.CohesiveStrength,case['interface_adhesion_kPa'],atol=1e-7).all()
        assert np.allclose(s.FrictionalStrength,s.NormalEffectiveStress*np.tan(np.deg2rad(case['interface_friction_deg'])),rtol=1e-6,atol=1e-6)
        results.append(dict(**case,FoS_SLOPEW=fos,absolute_solver_check_difference=err,
                            pwp_transfer_check_kPa=pwp_error,exterior_X_kN_m=extx,exterior_Y_kN_m=exty,slices_actual=len(s)))
    df=pd.DataFrame(results);df.to_csv(OUT/'slopew_all_results.csv',index=False,encoding='utf-8-sig')
    paired=df.pivot(index=['variant','interface_adhesion_kPa','interface_friction_deg','right_K','rate_m_d','day','reservoir_level_m'],columns='field',values='FoS_SLOPEW').reset_index()
    paired.columns.name=None;paired['absolute_difference']=abs(paired.HIC_iPINN-paired.GeoStudio)
    paired['relative_difference_percent']=100*paired.absolute_difference/paired.GeoStudio
    paired.to_csv(OUT/'all_paired_results.csv',index=False,encoding='utf-8-sig')
    ref=paired[paired.variant=='reference'].copy()
    ref.to_csv(OUT/'factor_of_safety_timeseries.csv',index=False,encoding='utf-8-sig')
    summaries=[]
    for rate,g in ref.groupby('rate_m_d'):
        g=g.sort_values('day');last=g.iloc[-1];trans=g[g.day>0]
        summaries.append(dict(rate_m_d=float(rate),final_day=int(last.day),final_reservoir_level_m=float(last.reservoir_level_m),
            initial_GeoStudio_FoS=float(g.GeoStudio.iloc[0]),initial_HIC_iPINN_FoS=float(g.HIC_iPINN.iloc[0]),
            final_GeoStudio_FoS=float(last.GeoStudio),final_HIC_iPINN_FoS=float(last.HIC_iPINN),
            transient_FoS_MAE=float(trans.absolute_difference.mean()),
            transient_mean_relative_difference_percent=float(trans.relative_difference_percent.mean()),
            min_GeoStudio_FoS=float(g.GeoStudio.min()),min_GeoStudio_day=int(g.loc[g.GeoStudio.idxmin(),'day']),
            min_HIC_iPINN_FoS=float(g.HIC_iPINN.min()),min_HIC_iPINN_day=int(g.loc[g.HIC_iPINN.idxmin(),'day']),transient_snapshots=len(trans)))
    pd.DataFrame(summaries).to_csv(OUT/'factor_of_safety_summary.csv',index=False,encoding='utf-8-sig')
    save('factor_of_safety_summary.json',summaries)
    ends=paired.groupby(['variant','rate_m_d'],sort=False).tail(1)
    ends.to_csv(OUT/'sensitivity_and_diagnostic_endpoints.csv',index=False,encoding='utf-8-sig')
    for p,h in original_hashes.items():assert sha(p)==h,p
    for nm in ['hydraulic_version_verification.json']:
        shutil.copy2(SOURCE/nm,OUT/nm)
    save('solver_verification.json',dict(analyses=len(results),reference_analyses=int((df.variant=='reference').sum()),
        solver=str(SOLVER),solver_returncode=code,valid_results=len(results),
        MAE_against_exact_original_geometry_FoS=float(df.absolute_solver_check_difference.mean()),
        all_pressure_transfers_checked=True,all_prescribed_boundary_resultants_checked=True,
        all_slice_material_strengths_checked=True,all_basal_slice_effective_normal_stresses_positive=True,
        all_basal_heads_positive=bool((df.basal_head_min_m>0).all()),source_hashes_unchanged=True,
        specified_interface_preserved=True,source_files_checked=len(original_hashes),
        input_XML_sha256=sha(model),protocol_sha256=sha(OUT/'calculation_protocol.json')))
    archive=OUT/'HIC_GeoStudio_revised_interface_farfield.gsz'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        z.write(model,archive.stem+'.xml')
        for case in cases:
            for f in (RUN/case['name']).rglob('*'):
                if f.is_file():z.write(f,f.relative_to(RUN).as_posix())
    shutil.copy2(Path(__file__),OUT/Path(__file__).name)
    shutil.copy2(Path(__file__).with_name('build_slope_background.py'),OUT/'build_slope_background.py')
    print(json.dumps(summaries,indent=2,ensure_ascii=False),flush=True)
    print('Verified project:',archive,flush=True)

if __name__=='__main__': main()
