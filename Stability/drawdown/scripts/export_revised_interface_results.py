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
'指定 2.3°分界面稳定性复算：界面强度与远场土压力修正',
'此目录为当前修正版本。上一级目录保留的约 3.4 的结果采用旧边界假定，不宜与本版混用。',
'',
'一、核对发现',
'最新稿件 Fig. 1 和第 2.2 节将右边界定义为稳定的远场地下水边界，该边界是土体截面。仅施加水压力会漏掉远场土体的有效侧向应力。',
'2.3°底部分界面为土体—基岩接触面。原渗流工程未给出界面黏聚力、界面摩擦角或试验数据，不能把整体土体的黏聚力直接认定为界面黏聚力。',
'稿件中的上边界也是渗流截断面，未给定该面以上的定量地形和上覆荷载。因此本次继续以现有计算域构造理想化受力块体，不将结果解释为完整自然坡体的绝对安全系数。',
'',
'二、此次固定的基准假定',
'重度 gamma=18.5 kN/m3。土体参考内摩擦角 phi=15°，用于确定远场侧压力系数。',
'指定界面采用无胶结、粗糙接触假定：黏聚力 ci=0 kPa，界面摩擦角 delta=15°。',
'delta 保留上一版采用的 15°参考值；这是粗糙接触的理想化假定，并非界面试验结论。ci=0 也不是由原水力工程识别出来的参数。',
'左侧：库水位以下施加静水压力，暴露段外水压力为零。库水位仍为175-v*t。',
f'右侧：总水平压力=有效土压力+孔隙水压力；K0=1-sin(15°)={K0:.10f}，采用正常固结、静止应力参考状态。',
'右侧有效垂直应力 sigma_v_eff=18.5*(220-z)-9.807*max(195-z,0)。',
'右侧总水平应力 sigma_h=K0*sigma_v_eff+9.807*max(195-z,0)，方向向左；该截面剪应力取零。',
'上边界取现有域的等效水平顶面，不附加未知上覆荷载；外部竖向荷载为零。未由示意图比例推算上覆地形。',
'基底沿原指定分界面取孔压，水重度9.807 kN/m3；不另加体积渗流力，避免与孔压效应重复计入。',
'',
'三、力学参数及边界关系的依据',
'Feng et al. (2023), Table 1 的粉质黏土参数为 gamma=18.5 kN/m3、c=35 kPa、phi=15°，这里只保留其重度及土体摩擦角作为理想模型参考。',
'https://www.mdpi.com/2073-4441/15/9/1745',
'Zangerl et al. (2024), Section 4.2 在既有剪切带的理想化比较中采用 ci=0 的纯摩擦模型。该文说明这种建模假定的用法，并不证明本文接触面已达到残余状态，也没有提供本文 delta=15° 的实测依据。',
'https://www.mdpi.com/2076-3417/14/11/4631',
'FHWA GEC6, Section 6.3.2.2, Eq. (6-4) 给出 K0=(1-sin(phi))*OCR^sin(phi)；本次参考状态取OCR=1。',
'https://www.fhwa.dot.gov/engineering/geotech/pubs/010943.pdf',
'渗透系数接近只能提供材料类型参考，不能唯一确定强度参数或初始应力状态。',
'',
'四、不变的水力输入与滑面',
r'原 GeoStudio 数据来自 G:\Software\Pycharm\Project1\提交版程序\预测结果时间\GeoStudio批量结果_30m_40工况\下降。',
'原 fall.xml 实际体积含水率函数为 theta_r=0.08、theta_s=0.45、a=10 kPa、n=2、m=0.5；Ksat=0.58 m/d。',
'使用原工程已经生成的 node.csv 水头结果；未重新求解SEEP/W，未更改水力参数。',
'原渗透系数生成器 Estimate 中的旧 ResWC=0.18 元数据未被用来替换实际 theta_r=0.08 含水率函数，也未据此重生成曲线。原插值表保持原样，其20个原始有效控制点与HIC使用表格匹配。',
r'HIC-iPINN 沿用 G:\UBZ\Journal of Hydrology\HIC-iPINN_完整互补残差_20261111\evaluation\hic\new\fields_40rates_6601nodes.npz；epoch27600。',
'每个时刻的6601节点水头保持原样；底部161节点用于指定滑面孔压传递。滑面端点仍为(0,120)至(400,136.06566)m。',
f'计算前后核对了{verification["source_files_checked"]}个源文件/配对输入的哈希，均未改变。详情见 frozen_input_hashes.json。',
'',
'五、实际求解与验证',
'使用后台SLOPE/W 8.15.1.11236，简化Janbu法。基准组为57时刻×2种水头=114项分析，另42项为敏感性/原因分解，共156项。',
'在固定平面上，等效材料的强度代表界面强度；其重度代表上覆土体。此处没有赋予接触面有限厚度。',
'先从底部节点还原等效测压管水头线，再按原库水位统一两侧外水合力，并在右侧另加有效土压力合力。该测压管线不是浸润线。',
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
'三个末时刻水位分别为145.4、145.3、146.8m，不能仅依据三个末时刻值将差别全部归因于下降速率。',
'',
'七、原结果变化的来源',
diagnostic[['variant','rate_m_d','GeoStudio','HIC_iPINN']].to_string(index=False),
'previous：旧两侧仅水压力、ci=35、delta=15；boundary_only：只补上右侧土压力；reference：进一步将界面ci设为0。',
f'以0.8m/d第37天为例，右侧新增有效土压力合力为{force.right_effective_earth_force_kN_m:.3f}kN/m，左侧水压力{force.left_water_force_kN_m:.3f}kN/m，右侧水压力{force.right_water_force_kN_m:.3f}kN/m。',
'两种水头输入使用完全相同的外部水位、土压力和界面参数。',
'',
'八、敏感性结果及适用范围',
short_sensitivity[['variant','rate_m_d','interface_adhesion_kPa','interface_friction_deg','right_K','GeoStudio','HIC_iPINN']].to_string(index=False),
'delta=10°、12.5°、15°以及K=0.5、K0、1.0是预先设定的比较情景；ci=10kPa也仅用于敏感性分析。它们不是实测值、统计置信区间或已经识别的现场上下限。',
'例如2.7m/d末时刻，当其余基准参数不变、delta由10°变为15°时，GeoStudio水头对应FoS由约1.074变为1.632。这说明绝对FoS仍依赖未测定的界面强度。',
'本次可以评价预测水头作为指定滑面稳定性分析输入的一致性；完整自然边坡的安全评价还需要上覆地形/荷载、界面试验参数和合理的完整力学域。',
'未改动稿件。若用于审稿补充，应同时说明这些新增力学假定，继续区分水力场预测与耦合变形/破坏评估。',
]
(OUT/'复算结果与参数说明.txt').write_text('\n'.join(lines),encoding='utf-8-sig')
(SOURCE/'当前结果版本说明.txt').write_text('当前版本：revised_interface_farfield 子目录。\n已将右侧自由水面假定改为远场土体截面，并采用单独的界面强度假定。\n上一级目录旧约3.4的FoS保留用于追溯，不作为当前基准结果。\n原始2.3度底面和theta_r=0.08水力结果未改变。\n',encoding='utf-8-sig')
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
