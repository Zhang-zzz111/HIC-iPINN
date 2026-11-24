from pathlib import Path
import xml.etree.ElementTree as ET
import copy, json, sys
import numpy as np

sys.stdout.reconfigure(encoding='utf-8')
OUT=Path(r'G:\UBZ\Journal of Hydrology\审稿意见12_稳定性对比_20261112')
GEO=Path(r'G:\Software\Pycharm\Project1\提交版程序\预测结果时间\GeoStudio批量结果_30m_40工况\下降\fall.xml')
WORK=OUT/'slope_batch'
WORK.mkdir(exist_ok=True)
def elem(parent,tag,text=None,**attrs):
    c=ET.SubElement(parent,tag,attrs)
    if text is not None:c.text=str(text)
    return c

def build(path,method='Janbu',dry=True,rate=0.8,day=37,field='GeoStudio',face_epsilon=0.0001,name='Basal_Interface'):
    source=ET.parse(GEO).getroot()
    root=ET.Element('GSIData',Version='8.15')
    root.append(copy.deepcopy(source.find('FileInfo')))
    analyses=elem(root,'Analyses',Len='1')
    a=elem(analyses,'Analysis')
    for k,v in [('ID',1),('Name',name),('Kind','SLOPE/W'),('Method',method),('ToSolve','true'),('NumSlices',160),('SlipSurfaceOption','FullySpecified'),('SlipDirection','RightToLeft'),('SlopePWPCondSource','None' if dry else 'PiezoLine')]:elem(a,k,v)
    ts=elem(elem(a,'TimeIncrements'),'TimeSteps',Len='1');elem(ts,'TimeStep',Save='true')
    contexts=elem(root,'Contexts',Len='1');cx=elem(contexts,'Context');elem(cx,'AnalysisID',1);elem(cx,'IsDefined','true')
    mat=elem(cx,'RegionUsesMaterials',Len='1');elem(mat,'RegionUsesMaterial',ID='1',UsesID='3')
    for tag in ['Coordinates','GeometryItems','Materials','Functions']:
        root.append(copy.deepcopy(source.find(tag)))
    # Trial numerical treatment of vertical release faces; must be verified
    # against the exact original block before any scientific result is reported.
    for p in root.find('GeometryItems/Points'):
        if p.get('ID')=='1':p.set('X',str(400-face_epsilon))
        if p.get('ID')=='2':p.set('X',str(face_epsilon))
    for mat in root.find('Materials'):
        sm=mat.find('SlopeModel')
        if sm is None:sm=elem(mat,'SlopeModel')
        sm.text='MohrCoulomb'
        ss=mat.find('StressStrain')
        if ss is None:ss=elem(mat,'StressStrain')
        for k,v in [('UnitWeight',18.5),('CohesionPrime',35),('PhiPrime',15),('UnsatPhiB',0)]:
            n=ss.find(k)
            if n is None:n=elem(ss,k)
            n.text=str(v)
    items=elem(root,'SlopeItems',Len='1');it=elem(items,'SlopeItem');elem(it,'AnalysisID',1);entry=elem(it,'Entry')
    elem(entry,'SlipSurfaceLimit',XLeft='0',YLeft='120',XRight='400',YRight='136.06566')
    data=elem(entry,'DataPoints',Len='4')
    for i,x,y in [(1,-1,119.95983585),(2,0,120),(3,400,136.06566),(4,401,136.10582415)]:elem(data,'DataPoint',Number=str(i),X=str(x),Y=str(y))
    fs=elem(entry,'FullySpecifiedSlipSurfaces',Len='1');f=elem(fs,'FullySpecifiedSlipSurface');elem(f,'ID',1);dp=elem(f,'DataPoints',Len='4')
    for i in range(1,5):elem(dp,'DataPoint',i)
    if not dry:
        source_npz=OUT/'paired_hydraulic_inputs'/f'drawdown_{str(rate).replace(".","p")}_paired.npz'
        paired=np.load(source_npz)
        base=np.arange(0,6601,41);di=int(np.flatnonzero(paired['day']==day)[0])
        heads=paired[f'{field}_pressure_head_m'][di,base]+paired['z_m'][base]
        data.set('Len',str(4+len(base)))
        plines=elem(entry,'PiezometricLines',Len='1');pl=elem(plines,'PiezometricLine');elem(pl,'ID',1)
        pp=elem(pl,'DataPoints',Len=str(len(base)))
        for j,(x,h) in enumerate(zip(paired['x_m'][base],heads),5):
            elem(data,'DataPoint',Number=str(j),X=f'{x:.12g}',Y=f'{h:.12g}');elem(pp,'DataPoint',j)
        links=elem(entry,'MaterialUsesPiezs',Len='1');elem(links,'MaterialUsesPiez',ID='3',UsesID='1')
    waters=elem(root,'WaterItems',Len='1');w=elem(waters,'WaterItem');elem(w,'AnalysisID',1);we=elem(w,'Entry');ri=elem(we,'ResultInputInfo');elem(ri,'Option','None' if dry else 'PiezoLine');elem(we,'UnitWaterWeight',9.807)
    ET.indent(root,space='  ');ET.ElementTree(root).write(path,encoding='utf-8',xml_declaration=True)
    return root

if __name__=='__main__':
    build(WORK/'dry_template.xml')
    build(WORK/'wet_template.xml',dry=False,name='Wet_Basal')
