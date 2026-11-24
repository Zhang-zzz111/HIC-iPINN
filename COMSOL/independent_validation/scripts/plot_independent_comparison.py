from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

OUT=Path(__file__).resolve().parent
report=json.loads((OUT/'comparison_details.json').read_text(encoding='utf-8'))
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.titlesize':11,'axes.labelsize':10,'savefig.dpi':220})

fig,ax=plt.subplots(2,3,figsize=(14,7.4),layout='constrained')
for row,d in enumerate(['rise','fall']):
    df=pd.read_csv(OUT/f'{d}_steady_aligned.csv');line=pd.read_csv(OUT/f'{d}_steady_phreatic.csv')
    x=df.x_m.to_numpy().reshape(161,41);z=df.z_m.to_numpy().reshape(161,41)
    geo=df.GeoStudio_pressure_head_m.to_numpy().reshape(161,41)
    com=df.COMSOL_independent_pressure_head_m.to_numpy().reshape(161,41)
    diff=com-geo
    label='Rise initial state' if d=='rise' else 'Drawdown initial state'
    for col,field in enumerate([geo,com,diff]):
        a=ax[row,col]
        if col<2:
            m=a.pcolormesh(x,z,field,shading='gouraud',cmap='viridis',vmin=-80,vmax=65)
            a.plot(line.x_m,line.GeoStudio_z_m,'k-',lw=1.2,label='GeoStudio')
            a.plot(line.x_m,line.COMSOL_independent_z_m,color='#ef4444',ls='--',lw=1.2,label='COMSOL')
            a.set_title(label+'\n'+('GeoStudio' if col==0 else 'COMSOL: independently solved'))
            fig.colorbar(m,ax=a,label='Pressure head (m)',shrink=.83)
        else:
            bound=max(float(np.max(np.abs(diff))),1e-8)
            m=a.pcolormesh(x,z,diff,shading='gouraud',cmap='RdBu_r',norm=TwoSlopeNorm(0,-bound,bound))
            a.set_title(label+'\nCOMSOL minus GeoStudio')
            fig.colorbar(m,ax=a,label='Difference (m)',shrink=.83)
            value=next(s for s in report['steady'] if s['direction']==d)['pressure_head']['mae_m']
            a.text(.98,.04,f'MAE = {value:.6f} m',transform=a.transAxes,ha='right',bbox={'facecolor':'white','edgecolor':'none','alpha':.9})
        a.set(xlim=(0,400),ylim=(118,222),xlabel='Distance x (m)',ylabel='Elevation z (m)')
ax[0,1].legend(loc='upper left',framealpha=.95)
fig.savefig(OUT/'independent_steady_fields.png');fig.savefig(OUT/'independent_steady_fields.pdf');plt.close(fig)

if len(report['transient'])==6:
    fig,ax=plt.subplots(2,3,figsize=(13.8,7.6),layout='constrained')
    for row,d in enumerate(['rise','fall']):
        for col,rate in enumerate([.8,2.7,4.7]):
            stem=f'{d}_{rate:.1f}'.replace('.','p');f=pd.read_csv(OUT/f'{stem}_phreatic.csv')
            rec=next(t for t in report['transient'] if t['direction']==d and t['rate_m_d']==rate)
            a=ax[row,col]
            a.plot(f.x_m,f.GeoStudio_z_m,color='#111827',lw=1.8,label='GeoStudio')
            a.plot(f.x_m,f.COMSOL_own_initial_z_m,color='#d62728',ls='--',lw=1.6,label='COMSOL: own initial field')
            a.plot(f.x_m,f.HIC_iPINN_saved_z_m,color='#1f77b4',ls=':',lw=1.4,label='HIC-iPINN (saved prediction)')
            a.set_title(('Rise' if d=='rise' else 'Drawdown')+f': {rate:g} m/d, Day {rec["day"]}')
            # Full spatial extent is retained; every column enters the MAE.
            a.set(xlim=(0,400),xlabel='Distance x (m)',ylabel='Phreatic elevation (m)')
            a.grid(alpha=.2)
            a.text(.97,.94 if d=='rise' else .04,f'COMSOL-GeoStudio MAE: {rec["COMSOL_GeoStudio_phreatic"]["mae_m"]:.4f} m',transform=a.transAxes,ha='right',va='top' if d=='rise' else 'bottom',fontsize=9,bbox={'facecolor':'white','edgecolor':'none','alpha':.9})
    handles,labels=ax[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='outside upper center',ncol=3,frameon=False)
    fig.savefig(OUT/'independent_transient_phreatic_lines.png');fig.savefig(OUT/'independent_transient_phreatic_lines.pdf');plt.close(fig)
    fig,ax=plt.subplots(2,3,figsize=(13.8,7.2),layout='constrained')
    for row,d in enumerate(['rise','fall']):
        for col,rate in enumerate([.8,2.7,4.7]):
            stem=f'{d}_{rate:.1f}'.replace('.','p');f=pd.read_csv(OUT/f'{stem}_aligned.csv')
            rec=next(t for t in report['transient'] if t['direction']==d and t['rate_m_d']==rate)
            a=ax[row,col];v=f.COMSOL_own_minus_GeoStudio_m.to_numpy().reshape(161,41)
            bound=max(float(np.max(abs(v))),1e-8)
            im=a.pcolormesh(f.x_m.to_numpy().reshape(161,41),f.z_m.to_numpy().reshape(161,41),v,shading='gouraud',cmap='RdBu_r',norm=TwoSlopeNorm(0,-bound,bound))
            a.set_title(('Rise' if d=='rise' else 'Drawdown')+f': {rate:g} m/d, Day {rec["day"]}')
            a.set(xlim=(0,400),ylim=(118,222),xlabel='Distance x (m)',ylabel='Elevation z (m)')
            a.text(.98,.04,f'MAE = {rec["COMSOL_GeoStudio_pressure"]["mae_m"]:.4f} m',ha='right',transform=a.transAxes,bbox={'facecolor':'white','edgecolor':'none','alpha':.9})
            fig.colorbar(im,ax=a,label='COMSOL - GeoStudio (m)',shrink=.85)
    fig.savefig(OUT/'independent_transient_pressure_difference.png');fig.savefig(OUT/'independent_transient_pressure_difference.pdf');plt.close(fig)
print('Saved comparison figures.')
