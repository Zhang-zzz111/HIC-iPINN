"""Scientific tables/figures for reviewer 11, generated from audited outputs."""
from pathlib import Path
import argparse,csv,json,math
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "GeoStudio/hydraulic_sensitivity/scripts"))
import review11_reference as base
from review11_vg_reference import CASES
from train import CASES_HIC, ROOT, DATA, OUTPUT, mesh_index, column_line, gate, evaluate, import_file
import torch

OUT = OUTPUT / 'report'

def write_table(path,rows):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def load(group):return np.load(DATA/'references'/group/'drawdown_2p7.npz')

def reference_summary():
    gate();OUT.mkdir(parents=True,exist_ok=True);grid,elements=mesh_index()
    uniform=load('vg_uniform')['psi'];old=load('baseline_control')['psi']
    _,lines0=column_line(grid,uniform[-1]);xp=np.unique(grid[:,1])
    initial0=column_line(grid,uniform[0])[1]
    rows=[]
    for case,(ks,a,n) in CASES.items():
        if case=='vg_uniform':continue
        psi=load(case)['psi'];ldiff=[]
        for day in range(1,12):ldiff.append(abs(column_line(grid,psi[day])[1]-column_line(grid,uniform[day])[1]).mean())
        rows.append({'case':case,'Ks_m_d':ks,'a_kPa':a,'n':n,'theta_r':.08,
                     'pressure_head_mean_absolute_change_day11_m':float(abs(psi[-1]-uniform[-1]).mean()),
                     'phreatic_elevation_mean_absolute_change_day11_m':float(ldiff[-1]),
                     'pressure_head_mean_absolute_change_days1to11_m':float(abs(psi[1:]-uniform[1:]).mean()),
                     'phreatic_elevation_mean_absolute_change_days1to11_m':float(np.mean(ldiff))})
    write_table(OUT/'hydraulic_sensitivity.csv',rows)
    h0=load('vg_uniform_multirate')['psi'];hrows=[]
    for label,(group,cv) in CASES_HIC.items():
        psi=load(group)['psi'];line=column_line(grid,psi[-1])[1]
        hrows.append({'case':label,'CV_Ks':cv,'mean_Ks_m_d':.58,'theta_r':.08,
                      'reference_pressure_head_mean_absolute_change_day11_m':float(abs(psi[-1]-h0[-1]).mean()),
                      'reference_phreatic_elevation_mean_absolute_change_day11_m':float(abs(line-column_line(grid,h0[-1])[1]).mean()),
                      'initial_pressure_head_mean_absolute_change_m':float(abs(psi[0]-h0[0]).mean())})
    write_table(OUT/'heterogeneity_reference_response.csv',hrows)
    summary={'status':'REFERENCE_COMPLETE','hydraulic_sensitivity':rows,'heterogeneity':hrows,
             'archived_vs_consistent_VGM_control':{'pressure_head_MAE_day11_m':float(abs(uniform[-1]-old[-1]).mean()),
             'pressure_head_MAE_days0to11_m':float(abs(uniform-old).mean()),
             'initial_pressure_head_MAE_m':float(abs(uniform[0]-old[0]).mean())}}
    base.save(OUT/'reference_summary.json',summary)
    spatial=np.load(ROOT/'protocol/spatial_field_samples.npz')
    fig,axes=plt.subplots(2,2,figsize=(11.8,7.5),layout='constrained')
    limits=(min(spatial['Ks_cv03'].min(),spatial['Ks_cv06'].min()),max(spatial['Ks_cv03'].max(),spatial['Ks_cv06'].max()))
    for ax,key,title in zip(axes[0],['Ks_cv03','Ks_cv06'],['(a) H1: CV = 0.3','(b) H2: CV = 0.6']):
        im=ax.tricontourf(grid[:,1],grid[:,2],spatial[key],levels=np.geomspace(*limits,20),norm=LogNorm(*limits),cmap='viridis')
        ax.set(xlabel='x (m)',ylabel='Elevation (m)',title=title,xlim=(0,400),ylim=(120,220))
        fig.colorbar(im,ax=ax,label=r'$K_s$ (m/d)',format='%.2f')
    ax=axes[1,0]
    for label,(group,cv) in CASES_HIC.items():
        xx,line=column_line(grid,load(group)['psi'][-1]);mask=xx<=140
        ax.plot(xx[mask],line[mask],label=f'{label}: CV = {cv:g}',linewidth=1.8)
    ax.set(xlim=(0,140),xlabel='x (m)',ylabel='Phreatic elevation (m)',title='(c) GeoStudio: 2.7 m/d, day 11');ax.legend(fontsize=9);ax.grid(alpha=.2)
    ax=axes[1,1];inds=np.arange(6)
    ax.bar(inds-.18,[r['pressure_head_mean_absolute_change_day11_m'] for r in rows],.36,label='Pressure head')
    ax.bar(inds+.18,[r['phreatic_elevation_mean_absolute_change_day11_m'] for r in rows],.36,label='Phreatic elevation')
    ax.set_xticks(inds,[r'$K_s-$',r'$K_s+$',r'$a-$',r'$a+$',r'$n-$',r'$n+$'])
    ax.set(ylabel='Mean absolute change (m)',title='(d) Parameter perturbations: ±20%, day 11');ax.legend(fontsize=9);ax.grid(axis='y',alpha=.2)
    fig.savefig(OUT/'reference_overview.png',dpi=240);fig.savefig(OUT/'reference_overview.pdf');plt.close(fig)
    text=['审稿意见11：GeoStudio参考数据阶段报告','',
          '已完成：六个单参数扰动工况，以及均质对照H0、非均质场H1/H2各六个速率工况。',
          '固定设置：残余含水率0.08、饱和含水率0.45、6601个有效节点、6400个四节点四边形单元；几何、初始稳态边界和库水位过程沿用原工程。',
          '各组分别求稳态，并用各自稳态结果初始化瞬态。所有保存时步收敛。非均质场的实际渗透系数已在25600个积分点核对。',
          '训练速率：1、2、3 m/d；验证速率：1.5、2.5 m/d；独立测试速率：2.7 m/d，日1—11。',
          '',
          '水力参数扰动：Ks=0.464/0.696 m/d；VG压力尺度a=8/12 kPa；n=1.6/2.4；其余参数保持对应基准值。',
          'a为压力尺度参数，a减小20%与其倒数增加20%并非同一扰动。',
          '非均质场：平均Ks=0.58 m/d；变异系数0.3、0.6。两组使用同一空间模式，仅改变幅度。',
          '采用64个随机Fourier特征近似平方指数协方差，名义水平/垂直相关长度40/10 m，固定随机种子20261114。',
          '平均值和变异系数按原网格积分点面积权重校准。该单一空间模式用于受控补充试验，不代表场地统计标定或随机场集合的概率结论。',
          '',
          '参考关系说明：原工程采用保存的估计渗透曲线；补充试验采用统一的VG–Mualem关系，并重新计算均质对照。',
          f'统一对照相对原工程在日11的全场压力水头平均绝对差为{summary["archived_vs_consistent_VGM_control"]["pressure_head_MAE_day11_m"]:.6f} m。',
          '参数敏感性和非均质响应均相对补充试验自己的均质对照计算。原工程、原HIC代码及其结果保持原样。',
          '',
          '日11水力响应的平均绝对变化（m；依次为压力水头、浸润线高程）：']
    text.extend(f'{r["case"]}: {r["pressure_head_mean_absolute_change_day11_m"]:.6f}, {r["phreatic_elevation_mean_absolute_change_day11_m"]:.6f}' for r in rows)
    text+=['','非均质响应相对H0的平均绝对变化（m；日11，依次为压力水头、浸润线高程）：']
    text.extend(f'{r["case"]}: {r["reference_pressure_head_mean_absolute_change_day11_m"]:.6f}, {r["reference_phreatic_elevation_mean_absolute_change_day11_m"]:.6f}' for r in hrows)
    text+=['','以上为水力响应变化，不是HIC-iPINN预测误差。HIC-iPINN误差将在完整训练、按验证集选定模型后，使用独立测试工况计算。',
           'HIC-iPINN保持原结构、门控参数和训练安排；非均质Ks(x,z)及其空间梯度同时进入PDE和边界通量。各组使用重新拟合的相应稳态初始网络。',
           '',
           '文献定位：',
           'Dai et al. (2019), Identifying spatial correlation structure of multimodal permeability in hierarchical media with Markov chain approach. DOI: 10.1016/j.jhydrol.2018.11.032',
           'https://www.sciencedirect.com/science/article/abs/pii/S0022169418308874',
           '该研究用于讨论渗透性空间相关结构；本文所选变异系数和相关长度是补充试验设定，并非从该文直接取得。',
           'Chen et al. (2025), Empowering a coupled hydrological-geotechnical model to simulate long-term vegetation dynamics and their impact on catchment-scale flood and landslide hazards. DOI: 10.1016/j.jhydrol.2025.133225',
           'https://research.tudelft.nl/en/publications/empowering-a-coupled-hydrological-geotechnical-model-to-simulate-/',
           '该研究用于讨论耦合水文—岩土过程与应用范围；不把降雨及植被驱动的流域灾害等同于本研究的库水位渗流算例。']
    (OUT/'参考数据核对报告.txt').write_text('\n'.join(text)+'\n',encoding='utf-8-sig')
    print(json.dumps(summary,ensure_ascii=False,indent=2));return summary

def summarize():
    summary=reference_summary();rows=[];preds={}
    for label,(group,cv) in CASES_HIC.items():
        checkpoint = torch.load(ROOT/'runs'/label/'checkpoints/best_route1.pt', map_location='cpu', weights_only=False)
        finished = {'selected_epoch': checkpoint['epoch']}
        metric=json.loads((ROOT/'runs'/label/'test_metrics.json').read_text(encoding='utf-8'))
        rows.append({'case':label,'CV_Ks':cv,'selected_epoch':finished['selected_epoch'],
                     'pressure_head_MAE_day11_m':metric['day11']['pressure_head_MAE_m'],
                     'phreatic_elevation_MAE_day11_m':metric['day11']['phreatic_elevation_MAE_m'],
                     'pressure_head_MAE_days1to11_m':metric['pressure_head_MAE_all_transient_days_m'],
                     'phreatic_elevation_MAE_days1to11_m':metric['phreatic_elevation_MAE_all_transient_days_m']})
        preds[label]=np.load(ROOT/'runs'/label/'test_2p7_predictions.npz')
    write_table(OUT/'HIC_validation.csv',rows)
    grid,elements=mesh_index();spatial=np.load(ROOT/'protocol/spatial_field_samples.npz')
    fig,axes=plt.subplots(2,3,figsize=(15,7.4),layout='constrained')
    limits=(min(spatial['Ks_cv03'].min(),spatial['Ks_cv06'].min()),max(spatial['Ks_cv03'].max(),spatial['Ks_cv06'].max()))
    for ax,key,title in zip(axes[0,:2],['Ks_cv03','Ks_cv06'],['(a) H1: CV = 0.3','(b) H2: CV = 0.6']):
        im=ax.tricontourf(grid[:,1],grid[:,2],spatial[key],levels=np.geomspace(*limits,20),norm=LogNorm(*limits),cmap='viridis')
        ax.set(xlabel='x (m)',ylabel='Elevation (m)',title=title,xlim=(0,400),ylim=(120,220));fig.colorbar(im,ax=ax,label=r'$K_s$ (m/d)',format='%.2f')
    ax=axes[0,2]
    for color,(label,data) in zip(['#333333','#1674b1','#d66b1e'],preds.items()):
        xx,ref=column_line(grid,data['reference_psi'][-1]);_,pred=column_line(grid,data['psi'][-1])
        mask=xx<=140
        ax.plot(xx[mask],ref[mask],color=color,linewidth=1.6,label=label+' GeoStudio');ax.plot(xx[mask],pred[mask],'--',color=color,linewidth=1.6,label=label+' HIC-iPINN')
    ax.set(xlim=(0,140),xlabel='x (m)',ylabel='Phreatic elevation (m)',title='(c) 2.7 m/d, day 11');ax.legend(fontsize=8,ncol=2);ax.grid(alpha=.2)
    limit=max(float(abs(d['psi'][-1]-d['reference_psi'][-1]).max()) for d in preds.values());levels=np.linspace(-limit,limit,25)
    for i,(label,data) in enumerate(preds.items()):
        ax=axes[1,i];error=data['psi'][-1]-data['reference_psi'][-1]
        im=ax.tricontourf(grid[:,1],grid[:,2],error,levels=levels,cmap='RdBu_r',extend='both')
        ax.set(xlabel='x (m)',ylabel='Elevation (m)',title=f'({chr(100+i)}) {label}: pressure-head difference',xlim=(0,400),ylim=(120,220))
        fig.colorbar(im,ax=ax,label='HIC-iPINN − GeoStudio (m)',format='%.2f')
    fig.savefig(OUT/'HIC_heterogeneity_validation.png',dpi=300);fig.savefig(OUT/'HIC_heterogeneity_validation.pdf');plt.close(fig)
    final={**summary,'status':'COMPLETE','HIC_validation':rows,'finished_at':base.now()};base.save(OUT/'final_results.json',final)
    paragraphs=['审稿意见11：补充计算完成报告','',
                'GeoStudio参考数据生成、核对，HIC-iPINN训练、验证与独立测试均已完成。',
                '残余含水率为0.08，原始网格和边界设置沿用；各组使用各自稳态初始场。原工程和结果未被覆盖。',
                '三组HIC-iPINN均按原30,000轮训练安排运行，最佳权重仅由1.5、2.5 m/d验证工况选择。2.7 m/d用于独立测试。','',
                '日11测试MAE（m；依次为压力水头、浸润线高程）：']
    paragraphs.extend(f'{r["case"]}（CV={r["CV_Ks"]:g}）：{r["pressure_head_MAE_day11_m"]:.6f}, {r["phreatic_elevation_MAE_day11_m"]:.6f}' for r in rows)
    paragraphs+=['','日1—11全部时刻测试MAE（m；依次为压力水头、浸润线高程）：']
    paragraphs.extend(f'{r["case"]}：{r["pressure_head_MAE_days1to11_m"]:.6f}, {r["phreatic_elevation_MAE_days1to11_m"]:.6f}' for r in rows)
    paragraphs+=['','六个参数扰动算例用于评价水力响应敏感性；H0/H1/H2用于检验给定渗透系数空间分布下的模型误差。',
                 '这三组模型分别训练，结果不应写成原均质模型无需新数据即可泛化到任意未知非均质土体。',
                 '两档非均质程度共用一个空间模式，未覆盖随机场实现之间的统计不确定性；相关长度固定，未单独开展相关长度敏感性分析。',
                 '正文可用一段说明补充分析及均质假设局限，详细设置、两张汇总表与图放在附录；无需改写论文主体结构。',
                 '表hydraulic_sensitivity.csv报告水力响应变化；表HIC_validation.csv报告独立测试误差。图HIC_heterogeneity_validation同时呈现空间Ks、浸润线和压力水头差。',
                 '设置与曲线对照说明详见“参考数据核对报告.txt”。']
    (OUT/'补充计算完成报告.txt').write_text('\n'.join(paragraphs)+'\n',encoding='utf-8-sig')

def predict_cases():
    rows = []
    for label in CASES_HIC:
        m = import_file(ROOT / 'sources' / label / 'hic.py', 'conductivity_' + label)
        m.T_MAX = 30.
        net = m.PINN_SpaceTime(width=128, depth=6, t0=0., t1=30.).to(m.device)
        checkpoint = torch.load(ROOT / 'runs' / label / 'checkpoints/best_route1.pt', map_location=m.device, weights_only=False)
        net.load_state_dict(checkpoint['model_state'])
        dest = OUTPUT / 'predictions' / label
        dest.mkdir(parents=True, exist_ok=True)
        metrics = evaluate(m, net, label, dest)
        rows.append(dict(case=label, pressure_MAE_m=metrics['pressure_head_MAE_all_transient_days_m'],
                         phreatic_MAE_m=metrics['phreatic_elevation_MAE_all_transient_days_m']))
    write_table(OUTPUT / 'predictions/metrics.csv', rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['reference', 'final', 'predict'])
    args = parser.parse_args()
    {'reference': reference_summary, 'final': summarize, 'predict': predict_cases}[args.mode]()
