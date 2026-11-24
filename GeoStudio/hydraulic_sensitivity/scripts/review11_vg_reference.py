"""Supplementary, internally consistent VG-Mualem reference family.

The archived project used an older separately estimated K table. This family
has its own uniform control, so changes of K-table convention are not counted
as parameter sensitivity. The archived source is never modified.
"""
import argparse, json, re, xml.etree.ElementTree as ET
import numpy as np
import review11_reference as base

CASES = {
    'vg_uniform': (.58,10.,2.),
    'vg_Ks_minus20': (.464,10.,2.),
    'vg_Ks_plus20': (.696,10.,2.),
    'vg_a_minus20': (.58,8.,2.),
    'vg_a_plus20': (.58,12.,2.),
    'vg_n_minus20': (.58,10.,1.6),
    'vg_n_plus20': (.58,10.,2.4),
}

def conductivity(s, ks, a, n):
    y=np.maximum(np.asarray(s,dtype=float)/a,1e-300)
    m=1-1/n
    l=np.logaddexp(0,n*np.log(y))
    se=np.exp(-m*l)
    term=-np.expm1((n-1)*np.log(y)-m*l)
    return ks*np.sqrt(se)*term**2

def prepare(case, rates=(2.7,)):
    folder=base.ROOT/'solver'/case
    if (folder/'reference.xml').exists():
        audit=json.loads((folder/'input_audit.json').read_text(encoding='utf-8'))
        assert audit.get('constitutive_family')=='VG-Mualem analytical, sampled densely for native GeoStudio interpolation'
        return
    ks,a,n=CASES[case]
    path,audit=base.prepare(case,rates=rates)
    tree=ET.parse(path)
    wc=tree.find('Functions/Material/Hydraulic/VolWCFns/VolWCFn/Function')
    wc.text=re.sub(r',A=[^,)]+',f',A={a:g}',wc.text)
    wc.text=re.sub(r',N=[^,)]+',f',N={n:g}',wc.text)
    assert 'ResWC=0.08' in wc.text
    fn=tree.find('Functions/Material/Hydraulic/KFns/KFn')
    pts=fn.find('Points'); pts.clear()
    suction=np.geomspace(1e-5,1e5,501)
    values=conductivity(suction,ks,a,n)
    for s,k in zip(suction,values): ET.SubElement(pts,'Point',X=format(s,'.17g'),Y=format(k,'.17g'))
    pts.set('Len',str(len(suction)))
    fn.find('Name').text='Supplementary consistent VG-Mualem K'
    fn.remove(fn.find('Estimate'))
    for hyd in tree.findall('Materials/Material/Hydraulic'):
        if hyd.get('KSat'):hyd.set('KSat',format(ks,'.17g'))
    tree.write(path,encoding='utf-8',xml_declaration=True)
    audit.update(project_sha256=base.sha(path),Ks_m_day=ks,a_kpa=a,n=n,m=1-1/n,
                 constitutive_family='VG-Mualem analytical, sampled densely for native GeoStudio interpolation',
                 conductivity_definition='K=Ks*Se^0.5*[1-(1-Se^(1/m))^m]^2; Se=[1+(suction_kPa/a)^n]^(-m)',
                 sensitivity_control='vg_uniform',
                 relation_to_archived_reference='Separate constitutive control: the original K table is retained only in baseline_control and legacy Ks tests; do not mix baselines.')
    base.save(folder/'input_audit.json',audit)

def run(case):
    prepare(case)
    base.run_and_audit(case)
    # Verify the material values actually exported by the native solver.
    import pandas as pd
    ks,a,n=CASES[case]
    df=pd.read_csv(base.ROOT/'solver'/case/'drawdown_2p7/011/gauss.csv')
    s=np.maximum(-df.PoreWaterPressure.to_numpy(),0)
    expected=conductivity(s,ks,a,n)
    expected[s==0]=ks
    actual=df.XFinalConductivity.to_numpy()
    mask=expected>1e-10
    rel=np.abs(actual[mask]/expected[mask]-1)
    theta=.08+.37*(1+(s/a)**n)**(-(1-1/n))
    result={'status':'PASS','K_relative_MAE':float(rel.mean()),'K_relative_max':float(rel.max()),
            'theta_MAE':float(abs(df.VolWaterContent.to_numpy()-theta).mean()),'theta_r':.08,
            'native_K_checked_points':int(mask.sum())}
    assert rel.max()<.005,result
    assert result['theta_MAE']<1e-6,result
    base.save(base.ROOT/'solver'/case/'constitutive_audit.json',result)
    print(case,result,flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('case',choices=['all',*CASES]);args=ap.parse_args()
    for case in (CASES if args.case=='all' else [args.case]):run(case)
