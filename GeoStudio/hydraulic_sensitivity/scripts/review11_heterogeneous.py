"""Smooth, deterministic spatial Ks fields and hidden native GeoStudio runs."""
from pathlib import Path
import argparse,itertools,json,math,subprocess,xml.etree.ElementTree as ET
import numpy as np
import pandas as pd
from scipy.optimize import brentq
import review11_reference as base
from review11_vg_reference import conductivity

SUPPORT=Path(__file__).resolve().parent/'review11_support'
ADDIN=Path(r'G:\Software\GEO-SLOPE\GeoStudio 8\AddIns\Review11Hydraulics20261114.dll')
ALL_RATES=(1.,2.,3.,1.5,2.5,2.7)

def gauss_mesh():
    _,root,grid=base.inputs()
    coords={int(i):np.array([x,z]) for i,x,z in grid}
    a=1/math.sqrt(3)
    loc=np.array([[-a,-a],[a,-a],[a,a],[-a,a]])
    signs=np.array([[-1,-1],[1,-1],[1,1],[-1,1]])
    shapes=(1+loc[:,0,None]*signs[None,:,0])*(1+loc[:,1,None]*signs[None,:,1])/4
    xy=[];weights=[];nid=[]
    for el in root.findall('MeshItems/Elements/EL'):
        ids=[int(s) for s in el.get('Node').split(',')]
        q=np.array([coords[i] for i in ids]); xy.append(shapes@q);nid.append(ids)
        for xi,eta in loc:
            dsx=signs[:,0]*(1+eta*signs[:,1])/4
            dse=signs[:,1]*(1+xi*signs[:,0])/4
            weights.append(abs(np.linalg.det(np.column_stack([dsx@q,dse@q]))))
    # Determine and verify the native quadrature numbering using its own field.
    control=base.ROOT/'solver/vg_uniform'
    node=pd.read_csv(control/'drawdown_2p7/011/node.csv').set_index('Node')
    head=np.array([[node.loc[i,'TotalHead']-coords[i][1] for i in ids] for ids in nid])
    calc=head@shapes.T*9.807  # Native GeoStudio water unit weight, verified from exported PWP/head.
    native=pd.read_csv(control/'drawdown_2p7/011/gauss.csv').PoreWaterPressure.to_numpy().reshape(-1,4)
    perms=list(itertools.permutations(range(4)))
    perm=min(perms,key=lambda p:np.mean(abs(calc[:,p]-native)))
    err=float(np.max(abs(calc[:,perm]-native)))
    assert err<2e-4,err
    xy=np.array(xy)[:,perm,:].reshape(-1,2)
    weights=np.array(weights).reshape(-1,4)[:,perm].reshape(-1)
    return grid,xy,weights,perm,err

def raw_field(xy, field):
    waves=np.asarray(field['wave_vectors']);phases=np.asarray(field['phases'])
    return np.cos(np.asarray(xy)@waves.T+phases).sum(axis=-1)*math.sqrt(2/len(phases))

def spatial_factor(xy,field,cv):
    params=field['levels'][str(cv)]
    g=(raw_field(xy,field)-field['g_mean'])/field['g_std']
    return np.exp(params['sigma']*g)/params['normalization']

def make_field():
    out=base.ROOT/'protocol/spatial_field.json'
    if out.exists():return json.loads(out.read_text(encoding='utf-8'))
    grid,xy,w,perm,err=gauss_mesh(); w=w/w.sum()
    rng=np.random.default_rng(20261114)
    waves=rng.normal(size=(64,2))/np.array([40.,10.])
    phases=rng.uniform(0,2*np.pi,64)
    field={'seed':20261114,'method':'64 random Fourier features of squared-exponential Gaussian covariance; one shared realization',
           'nominal_correlation_lengths_m':[40.,10.],'covariance_definition':'exp[-0.5*((dx/40)^2+(dz/10)^2)]',
           'wave_vectors':waves.tolist(),'phases':phases.tolist(),'theta_r':.08,
           'mean_Ks_m_d':.58,'levels':{},'native_gauss_permutation':list(perm),'gauss_PWP_reconstruction_max_kPa':err,
           'interpretation':'Illustrative controlled heterogeneity, not site-calibrated statistics or an ensemble uncertainty estimate.'}
    g=raw_field(xy,field);mu=float(w@g);std=float(np.sqrt(w@(g-mu)**2)); g=(g-mu)/std
    field.update(g_mean=mu,g_std=std)
    for cv in (0.,.3,.6):
        def stats(s):
            v=np.exp(s*g);v=v/(w@v)
            return math.sqrt(float(w@(v-1)**2))
        sigma=0. if cv==0 else brentq(lambda s:stats(s)-cv,.001,2.)
        norm=float(w@np.exp(sigma*g));factor=np.exp(sigma*g)/norm
        field['levels'][str(cv)]={'sigma':sigma,'normalization':norm,'area_mean_Ks':float(.58*(w@factor)),
                                 'area_CV_Ks':stats(sigma),'min_Ks':float(.58*factor.min()),'max_Ks':float(.58*factor.max())}
    base.save(out,field)
    np.savez_compressed(out.parent/'spatial_field_samples.npz',node_id=grid[:,0].astype(int),x=grid[:,1],z=grid[:,2],
                        gauss_x=xy[:,0],gauss_z=xy[:,1],gauss_weight=w,
                        Ks_cv03=.58*spatial_factor(grid[:,1:],field,.3),Ks_cv06=.58*spatial_factor(grid[:,1:],field,.6))
    return field

def compile_addin(field, cv):
    vals=lambda v:','.join(format(float(x),'.17g') for x in v)
    waves=np.array(field['wave_vectors'])
    code='''// Deterministic smooth Ks heterogeneity for reviewer 11 supplementary cases.
// Native interface follows the official GeoStudio Add-Ins SDK; no GUI required.
using System;
internal static class FieldData {
 internal static readonly double[] Kx={KX};
 internal static readonly double[] Kz={KZ};
 internal static readonly double[] Phase={PHASE};
}
public class R11Function : Gsi.Function {
 public double Ks=0.58, A=10.0, N=2.0;
 public double Calculate(double pressure) {
  double factor=1.0;
  if(SPATIALSIGMA!=0.0) {
   double x=GetParam(Gsi.DataParamType.eXCoord),z=GetParam(Gsi.DataParamType.eYCoord);
    double g=0.0;
    for(int i=0;i<FieldData.Kx.Length;i++)g+=Math.Cos(FieldData.Kx[i]*x+FieldData.Kz[i]*z+FieldData.Phase[i]);
    g=(g*Math.Sqrt(2.0/FieldData.Kx.Length)-GMEAN)/GSTD;
    factor=Math.Exp(SPATIALSIGMA*g)/SPATIALNORM;
  }
  if(pressure>=0.0)return Ks*factor;
  double y=-pressure/A,m=1.0-1.0/N;
  double se=Math.Pow(1.0+Math.Pow(y,N),-m);
  double term=1.0-Math.Pow(y,N-1.0)*se;
  return Ks*factor*Math.Sqrt(se)*term*term;
 }
}
'''
    for key,value in [('KX','{'+vals(waves[:,0])+'}'),('KZ','{'+vals(waves[:,1])+'}'),('PHASE','{'+vals(field['phases'])+'}'),
                      ('GMEAN',format(field['g_mean'],'.17g')),('GSTD',format(field['g_std'],'.17g')),
                      ('SPATIALSIGMA',format(field['levels'][str(cv)]['sigma'],'.17g')),('SPATIALNORM',format(field['levels'][str(cv)]['normalization'],'.17g'))]:
        code=code.replace('{'+key+'}',value) if key in ('KX','KZ','PHASE') else code.replace(key,value)
    assembly={0.:'R11U',.3:'R11H1',.6:'R11H2'}[cv]
    source=base.ROOT/'code'/(assembly+'.cs');source.parent.mkdir(parents=True,exist_ok=True)
    if source.exists():assert source.read_text(encoding='utf-8')==code
    else:source.write_text(code,encoding='utf-8')
    target=source.with_suffix('.dll')
    if not target.exists():
        subprocess.run([r'C:\Windows\Microsoft.NET\Framework\v4.0.30319\csc.exe','/nologo','/target:library',
                       r'/reference:G:\Software\GEO-SLOPE\GeoStudio 8\Bin\MNGSRV.dll','/out:'+str(target),str(source)],check=True,creationflags=0x08000000)
    destination=ADDIN.parent/target.name
    destination.parent.mkdir(parents=True,exist_ok=True)
    if destination.exists():assert base.sha(destination)==base.sha(target)
    else:destination.write_bytes(target.read_bytes())
    return target

def prepare(case,cv,rates):
    field=make_field();dll=compile_addin(field,cv)
    folder=base.ROOT/'solver'/case
    if (folder/'reference.xml').exists():return field
    path,audit=base.prepare(case,rates=rates)
    tree=ET.parse(path);fn=tree.find('Functions/Material/Hydraulic/KFns/KFn')
    params=field['levels'][str(cv)]
    fn.find('Function').text=(f'External(OutputParam=XConductivity,InputParam=PoreWaterPressure,Assembly={dll.stem},'
                             'Function=R11Function,Field.Ks=0.58,Field.A=10,Field.N=2)')
    fn.find('Points').clear();fn.find('Points').set('Len','0');fn.remove(fn.find('Estimate'))
    fn.find('Name').text=f'Smooth spatial VG-Mualem, CV={cv}'
    tree.write(path,encoding='utf-8',xml_declaration=True)
    audit.update(project_sha256=base.sha(path),spatial_CV=cv,spatial_field_definition=str(base.ROOT/'protocol/spatial_field.json'),
                 addin=str(dll),addin_sha256=base.sha(dll),conductivity_definition='K(x,z,psi)=Ks(x,z)*VG-Mualem relative conductivity',
                 steady_initial_field='Recomputed for this spatial Ks field, same original steady boundary conditions',
                 sensitivity_control='vg_uniform',mean_Ks_m_d=.58,spatial_statistics=params)
    base.save(folder/'input_audit.json',audit)
    return field

def run(case,cv,rates):
    field=prepare(case,cv,rates);base.run_and_audit(case,rates=rates)
    grid,xy,w,perm,err=gauss_mesh()
    factor=spatial_factor(xy,field,cv)
    reports=[]
    for rate in rates:
        name='drawdown_'+str(float(rate)).replace('.','p');day=math.floor(30/rate+1e-9)
        df=pd.read_csv(base.ROOT/'solver'/case/name/f'{day:03d}/gauss.csv')
        s=np.maximum(-df.PoreWaterPressure.to_numpy(),0)
        k=conductivity(s,.58,10,2)*factor;k[s==0]=.58*factor[s==0]
        errk=abs(df.XFinalConductivity.to_numpy()/k-1)
        assert errk.max()<1e-5,(case,rate,errk.max())
        theta=.08+.37/np.sqrt(1+(s/10)**2)
        errt=float(abs(df.VolWaterContent.to_numpy()-theta).mean());assert errt<1e-6
        reports.append({'rate':rate,'K_relative_MAE':float(errk.mean()),'K_relative_max':float(errk.max()),'theta_MAE':errt})
    audit={'status':'PASS','CV':cv,'mean_Ks':.58,'theta_r':.08,'native_spatial_coefficient_verified_at_25600_gauss_points':True,'cases':reports}
    if cv==0:
        a=np.load(base.ROOT/'references'/case/'drawdown_2p7.npz')['psi'];b=np.load(base.ROOT/'references/vg_uniform/drawdown_2p7.npz')['psi']
        audit['analytic_addin_vs_dense_table_pressure_MAE_m']=float(abs(a-b).mean())
        assert audit['analytic_addin_vs_dense_table_pressure_MAE_m']<.001
    base.save(base.ROOT/'solver'/case/'constitutive_audit.json',audit)
    print(case,audit,flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('case',choices=['control','H0','H1','H2','all']);a=ap.parse_args()
    jobs=[('control','vg_addin_uniform_v2',0.,(2.7,)),('H0','vg_uniform_multirate',0.,ALL_RATES),('H1','heter_cv03',.3,ALL_RATES),('H2','heter_cv06',.6,ALL_RATES)]
    for label,case,cv,rates in jobs:
        if a.case in ('all',label):run(case,cv,rates)
