"""Rebuild corrected native-table datasets and Figures 6 and 8."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.stats import norm
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ENGINE=Path(__file__).resolve().parent
HERE=ENGINE.parent
R=json.loads((HERE/'results/one_sided_summary.json').read_text())
P=R['models'][0];SF=R['sfdr'];SENS=R['sampling_sensitivity']
def pct(x,n=2):return f'{100*x:.{n}f}%'
models=R['fixed']+R['models']
labels=['Common count, K = 1','Common count, K = 6','Heterogeneous, Gaussian','Heterogeneous, positive effects','Sparse genuine, Gaussian','Sparse genuine, positive effects']
t3=[['Model','Mean K','Null\nprevalence','Log\nlikelihood','Family\nFDR','Selected\nFDR']]
for label,row in zip(labels,models):
    t3.append([label,f"{row['mean_K']:.1f}",f"{row['null_prevalence']:.4f}",f"{row['loglik']:.3f}",pct(row['family_FDR']),pct(row['selected_FDR'])])
t4=[['Sampling model','N','Mean K','π₀','Selected FDR']]
for row in SENS:t4.append([row['method'],'212',f"{row['mean_K']:.1f}",f"{row['null_prevalence']:.4f}",f"{row['selected_FDR']:.4f}"])
t5=[['K','Shared status\nFDR at c = 1.6449','Shared status\nc for q = 10%','Independent statuses\nFDR at c = 1.6449','Independent statuses\nc for q = 10%']]
for row in SF['table5']:t5.append([str(row['K']),pct(row['shared_FDR']),f"{row['shared_cutoff']:.4f}",pct(row['iid_FDR']),f"{row['iid_cutoff']:.4f}"])
t6=[['Error correlation ρ','FDR at c = 1.6449','Threshold for q = 10%']]
for row in SF['table6']:t6.append([f"{row['rho']:.1f}",pct(row['FDR']),f"{row['cutoff']:.4f}"])

for name,rows in [('Table_3',t3),('Table_4_Panel_A',t4),('Table_5',t5),('Table_6',t6)]:
    pd.DataFrame(rows[1:],columns=rows[0]).to_csv(HERE/'results'/f'{name}.csv',index=False)
t7=SF['table7']
pd.DataFrame([
    ['Pre-specified approval event: maximum score at least 3.2',pct(t7['threshold_event']),'Passes the threshold-based SFDR rule'],
    ['Exact winning discovery score: 3.2',pct(t7['exact_score']),'Fails an exact-evidence posterior rule'],
    ['Exact discovery score 3.2 and independent validation score 2.0',pct(t7['with_validation']),'Passes the exact-evidence posterior rule']
],columns=['Conditioning information','Null probability','Decision at q = 10%']).to_csv(HERE/'results/Table_7.csv',index=False)

figdir=HERE/'figures';figdir.mkdir(exist_ok=True)
st=pd.read_csv(ENGINE/'archive_inputs/results/predictor_discovery_statistics.csv')
pi=P['atom_weight'];mu=P['delta1'];tau=P['tau1'];budget=P['p'];s=st.se.to_numpy()
plt.rcParams.update({'font.family':'serif','font.size':11,'axes.labelsize':11,'legend.fontsize':9,'mathtext.fontset':'dejavuserif'})
z=np.linspace(-3,12,2200);sig=np.sqrt(1+(tau/s[:,None])**2)
F0=norm.cdf(z);f0=norm.pdf(z)
F1=norm.cdf((z[None,:]-mu/s[:,None])/sig)
f1=norm.pdf((z[None,:]-mu/s[:,None])/sig)/sig
G=pi*F0[None,:]+(1-pi)*F1;g=pi*f0[None,:]+(1-pi)*f1
Hprime=budget/(1-(1-budget)*G)**2
x=z[None,:]*s[:,None]
m=mu+tau*tau/(s[:,None]**2+tau*tau)*(x-mu)
v=s[:,None]*tau/np.hypot(s[:,None],tau)
null=np.mean(Hprime*(pi*f0[None,:]+(1-pi)*f1*norm.cdf(-m/v)),axis=0)
total=np.mean(Hprime*g,axis=0);positive=total-null
fig,ax=plt.subplots(figsize=(7.6,4.7))
ax.plot(z,null,label='Selected null candidate weighted density',lw=2)
ax.plot(z,-positive,label='Selected positive-effect candidate weighted density (inverted)',lw=2)
mask=z>=R['zcrit'];ax.fill_between(z[mask],0,null[mask],alpha=.3)
ax.fill_between(z[mask],0,-positive[mask],alpha=.2)
ax.axvline(R['zcrit'],ls='--',color='black',lw=1.2);ax.axhline(0,color='black',lw=.6)
ax.set(xlabel='Predictor-specific studentized statistic',ylabel='Weighted density',xlim=(-2,12))
ax.legend(frameon=False,loc='upper right');fig.tight_layout()
fig.savefig(figdir/'Figure_6.png',dpi=300,bbox_inches='tight');plt.close(fig)

# Figure 8 curves and q=10% thresholds are unchanged; extend its axis to include
# the corrected unadjusted one-sided hurdle used in Tables 5 and 6.
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10})
xx=np.linspace(R['zcrit'],5,420);colors=['#333333','#436b90','#a35f38']
fig,axes=plt.subplots(1,2,figsize=(10,3.72),sharey=True)
u,w=np.polynomial.legendre.leggauss(160)
for k,color in zip([1,10,20],colors):
    a0=-np.expm1(k*norm.logcdf(xx));a1=-np.expm1(k*norm.logcdf(xx-2))
    sh=.9*a0/(.9*a0+.1*a1)
    # Integral on [c, 12] is sufficient at machine precision for N(0,1).
    zz=xx[:,None]+(u[None,:]+1)*(12-xx[:,None])/2
    ww=w[None,:]*(12-xx[:,None])/2
    gg=.9*norm.cdf(zz)+.1*norm.cdf(zz-2)
    num=k*.9*np.sum(ww*norm.pdf(zz)*gg**(k-1),axis=1)
    den=-np.expm1(k*np.log(.9*norm.cdf(xx)+.1*norm.cdf(xx-2)))
    axes[0].plot(xx,sh,color=color,lw=1.8,label=f'K = {k}')
    axes[1].plot(xx,num/den,color=color,lw=1.8,label=f'K = {k}')
for ax,title in zip(axes,['Shared hypothesis status','Independent hypothesis statuses']):
    ax.axhline(.1,color='#777777',ls='--',lw=1,label='q = 10%')
    ax.set(xlim=(R['zcrit'],5),ylim=(0,.91),xlabel='Approval threshold c',title=title)
    ax.grid(alpha=.15);ax.spines[['top','right']].set_visible(False)
axes[0].set_ylabel('False discovery probability of selected strategy')
axes[1].legend(frameon=False,loc='upper right')
fig.tight_layout();fig.savefig(figdir/'Figure_8.png',dpi=240,bbox_inches='tight');plt.close(fig)

