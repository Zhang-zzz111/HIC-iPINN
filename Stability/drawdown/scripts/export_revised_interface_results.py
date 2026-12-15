from pathlib import Path
import json, shutil, sys, zipfile, hashlib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from recalculate_interface_farfield import OUT, SOURCE, K0

sys.stdout.reconfigure(encoding='utf-8')
df=pd.read_csv(OUT/'factor_of_safety_timeseries.csv')
summary=pd.read_csv(OUT/'factor_of_safety_summary.csv')
ends=pd.read_csv(OUT/'sensitivity_and_diagnostic_endpoints.csv')
forces=pd.read_csv(OUT/'slopew_all_results.csv')
verification=json.loads((OUT/'solver_verification.json').read_text(encoding='utf-8'))
table=summary[['rate_m_d','final_day','final_reservoir_level_m','final_GeoStudio_FoS','final_HIC_iPINN_FoS','transient_FoS_MAE','transient_mean_relative_difference_percent']]
table.to_csv(OUT/'Table_revised_interface_FoS.csv',index=False,encoding='utf-8-sig')

plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.8,'pdf.fonttype':42,'ps.fonttype':42})
fig,axs=plt.subplots(2,3,figsize=(10.5,5.8),gridspec_kw={'height_ratios':[2.25,1],'hspace':.24,'wspace':.25})
scaled=(df.HIC_iPINN-df.GeoStudio)*1000
lo=float(np.floor(scaled.min())-.3);hi=float(np.ceil(scaled.max())+.3)
for col,rate in enumerate([.8,2.7,4.7]):
    g=df[df.rate_m_d==rate].sort_values('day');m=summary[summary.rate_m_d==rate].iloc[0]
    a,b=axs[:,col]
    a.plot(g.day,g.GeoStudio,color='#155888',lw=1.8,label='GeoStudio head input')
    a.plot(g.day,g.HIC_iPINN,color='#bc512f',lw=1.2,ls='--',marker='o',markevery=max(1,len(g)//9),ms=4,mfc='white',label='HIC-iPINN head input')
    a.set_title(f'({chr(97+col)}) Drawdown: {rate:g} m/d',loc='left',fontsize=11)
    a.set_ylim(1.59,1.90);a.set_yticks([1.6,1.7,1.8,1.9]);a.tick_params(labelbottom=False)
    a.text(.05,.09,f'Transient FoS MAE = {m.transient_FoS_MAE:.6f}',transform=a.transAxes,fontsize=9)
    b.axhline(0,color='#8a9199',lw=.75)
    b.plot(g.day,1000*(g.HIC_iPINN-g.GeoStudio),color='#bc512f',marker='.',lw=1.2,ms=5)
    b.set_ylim(lo,hi);b.set_xlabel('Time (d)')
    for ax in (a,b):
        ax.set_xlim(0,g.day.max());ax.xaxis.set_major_locator(MaxNLocator(nbins=5,integer=True));ax.grid(axis='y',color='#e4e7eb',lw=.65)
    if col==0:
        a.set_ylabel('Factor of safety')
        b.set_ylabel(r'$F_{\mathrm{HIC}}-F_{\mathrm{Geo}}$ ($\times 10^{-3}$)')
    else:
        a.tick_params(labelleft=False);b.tick_params(labelleft=False)
handles,labels=axs[0,0].get_legend_handles_labels()
fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.52,1.01),ncol=2,frameon=False)
fig.text(.52,.925,r'Prescribed 2.3$^\circ$ interface: $c_i=0$ kPa, $\delta=15^\circ$; right boundary $K_0=0.7412$',ha='center',fontsize=10)
fig.subplots_adjust(top=.83,bottom=.12,left=.09,right=.985)
fig.savefig(OUT/'factor_of_safety_comparison.png',dpi=240,bbox_inches='tight')
fig.savefig(OUT/'factor_of_safety_comparison.pdf',bbox_inches='tight')
plt.close(fig)

labels={'previous':'Previous assumptions','boundary_only':'Add right earth pressure','reference':'Also set interface adhesion to zero'}
diagnostic=ends[ends.variant.isin(labels)].copy()
diagnostic.to_csv(OUT/'boundary_and_strength_effects.csv',index=False,encoding='utf-8-sig')
short_sensitivity=ends[ends.variant.isin(['reference','delta_10','delta_12p5','K_0p5','K_1p0','ci_10'])]
force=forces[(forces.variant=='reference')&(forces.rate_m_d==.8)&(forces.day==37)&(forces.field=='GeoStudio')].iloc[0]
all_trans=df[df.day>0]

lines=[
'2.3° 土体—基岩界面的稳定性分析',
'',
'一、计算域与边界',
'右侧远场土体截面承受有效侧向土压力和孔隙水压力。',
'预设滑动面沿土体与基岩的接触面延伸。',
'计算域上边界为水平面。',
'',
'二、基准参数',
'重度 gamma=18.5 kN/m3。土体参考内摩擦角 phi=15°，用于确定远场侧压力系数。',
'指定界面采用无胶结、粗糙接触假定：黏聚力 ci=0 kPa，界面摩擦角 delta=15°。',
'界面强度参数为粗糙接触模型的假定值。',
'左侧：库水位以下施加静水压力，暴露段外水压力为零。库水位为175-v*t。',
f'右侧：总水平压力=有效土压力+孔隙水压力；K0=1-sin(15°)={K0:.10f}，采用正常固结、静止应力参考状态。',
'右侧有效垂直应力 sigma_v_eff=18.5*(220-z)-9.807*max(195-z,0)。',
'右侧总水平应力 sigma_h=K0*sigma_v_eff+9.807*max(195-z,0)，方向向左；该截面剪应力取零。',
'顶部附加荷载为零。',
'基底孔压由滑面节点水头换算，水重度取 9.807 kN/m³。',
'',
'三、力学参数及边界关系的依据',
'土体重度和参考摩擦角取自 Feng et al. (2023) 表 1。',
'https://www.mdpi.com/2073-4441/15/9/1745',
'Zangerl et al. (2024) 第 4.2 节采用了 ci=0 的纯摩擦模型。',
'https://www.mdpi.com/2076-3417/14/11/4631',
'FHWA GEC6, Section 6.3.2.2, Eq. (6-4) 给出 K0=(1-sin(phi))*OCR^sin(phi)；参考状态取OCR=1。',
'https://www.fhwa.dot.gov/engineering/geotech/pubs/010943.pdf',
'强度参数和初始应力状态独立设定。',
'',
'四、水力输入与滑面',
'GeoStudio 参考场采用下降工况的节点总水头。',
'fall.xml 的体积含水率函数为 theta_r=0.08、theta_s=0.45、a=10 kPa、n=2、m=0.5；Ksat=0.58 m/d。',
'从 SEEP/W 的 node.csv 读取节点水头。',
'渗透系数插值表的 20 个有效控制点与 HIC-iPINN 的输入一致。含水率函数采用 theta_r=0.08，Estimate 中的 ResWC=0.18 为生成器元数据。',
'HIC-iPINN 采用第 27600 轮模型的预测结果。',
'从 6601 个节点中提取滑面上的 161 个节点，滑面端点为 (0,120) 和 (400,136.06566) m。',
'',
'五、求解与验证',
'使用后台SLOPE/W 8.15.1.11236，简化Janbu法。基准组为57时刻×2种水头=114项分析，另42项为敏感性/原因分解，共156项。',
'在固定平面上，等效材料的强度代表界面强度；其重度代表上覆土体。此处没有赋予接触面有限厚度。',
'滑面孔压由等效测压管水头线传递。两侧施加对应的水压力合力，右侧另加有效土压力合力。',
'水平合力按各自压力分布的作用高程施加；在软件中向块体内部水平移入1.25m不改变水平力的力矩。',
'为使SLOPE/W识别竖直侧面上的滑面端点，仅单独稳定性几何的顶部角点内移0.1mm，底部滑面和原水力几何保持不变。',
'全部结果用未移动任何顶点的原始几何进行独立整体力平衡核验。',
'F=[ci*L+(W*cos(alpha)-(P_R-P_L)*sin(alpha)-U)*tan(delta)]/[W*sin(alpha)+(P_R-P_L)*cos(alpha)]。',
'P_R=右侧有效土压力合力+右侧水压力合力；P_L=左侧库水压力合力；U=沿底部对孔压积分。',
f'156项结果全部通过孔压传递、边界合力、界面强度与基底有效压应力核验。与原始几何力平衡的FoS平均绝对差为{verification["MAE_against_exact_original_geometry_FoS"]:.3g}。',
'',
'六、基准结果',
table.to_string(index=False),
'初始安全系数：GeoStudio水头1.8695791，HIC-iPINN水头1.8695097。',
'MAE按每个下降工况已有day>0瞬态时刻等权计算，不包含初始时刻。表中两列安全系数均由同一个SLOPE/W方法计算，仅水头来源不同。',
f'三个工况所有54个瞬态时刻合并的FoS MAE={all_trans.absolute_difference.mean():.8f}。',
'三个末时刻水位分别为145.4、145.3、146.8m，安全系数随库水位和下降速率共同变化。',
'',
'七、边界荷载与界面强度的影响',
diagnostic[['variant','rate_m_d','GeoStudio','HIC_iPINN']].to_string(index=False),
'previous 为两侧水压力、ci=35 kPa、delta=15° 的工况。boundary_only 计入右侧土压力，reference 同时取 ci=0。',
f'以0.8m/d第37天为例，右侧新增有效土压力合力为{force.right_effective_earth_force_kN_m:.3f}kN/m，左侧水压力{force.left_water_force_kN_m:.3f}kN/m，右侧水压力{force.right_water_force_kN_m:.3f}kN/m。',
'两种水头输入使用完全相同的外部水位、土压力和界面参数。',
'',
'八、敏感性结果及适用范围',
short_sensitivity[['variant','rate_m_d','interface_adhesion_kPa','interface_friction_deg','right_K','GeoStudio','HIC_iPINN']].to_string(index=False),
'敏感性分析取 delta=10°、12.5°、15°，K=0.5、K0、1.0，另设 ci=10 kPa 的对照工况。',
'例如2.7m/d末时刻，当其余基准参数不变、delta由10°变为15°时，GeoStudio水头对应FoS由约1.074变为1.632。这说明绝对FoS仍依赖未测定的界面强度。',
'分析比较两种水头输入在指定滑面和力学参数下的安全系数。',
]
(OUT/'复算结果与参数说明.txt').write_text('\n'.join(lines),encoding='utf-8-sig')
(SOURCE/'当前结果版本说明.txt').write_text('revised_interface_farfield 包含采用远场土压力与界面抗剪强度参数的稳定性结果。\n',encoding='utf-8-sig')
for name in ['recalculate_interface_farfield.py','export_revised_interface_results.py']:
    shutil.copy2(Path(__file__).with_name(name),OUT/name)
archive=OUT/'HIC_GeoStudio_revised_interface_farfield.gsz'
with zipfile.ZipFile(archive) as z:
    assert z.testzip() is None
    assert hashlib.sha256(z.read(archive.stem+'.xml')).hexdigest()==verification['input_XML_sha256']
    assert sum(n.endswith('/001/slip_surface.csv') for n in z.namelist())==156
print(table.to_string(index=False))
print('Packaged project validated:',archive)
print('Figure:',OUT/'factor_of_safety_comparison.png')
