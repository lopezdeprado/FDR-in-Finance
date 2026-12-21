"""Regenerate all eight figures and publication-table datasets.

Exact PNGs embedded in the manuscript are supplied separately in
manuscript_figures/. Rebuilding retained figures can change raster dimensions
and font spacing; it preserves the plotted distributions and numerical inputs.
"""
from pathlib import Path
import json, shutil, runpy, sys
import numpy as np
import pandas as pd
from scipy.stats import norm
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

ENGINE=Path(__file__).resolve().parent
HERE=ENGINE.parent
ARCHIVE=ENGINE/'archive_inputs'
sys.path.insert(0,str(ARCHIVE))
import fdr_exhibits


def schematic():
    plt.rcParams.update({'font.family':'serif','mathtext.fontset':'dejavuserif'})
    fig,ax=plt.subplots(figsize=(13.8,6.0))
    ax.set(xlim=(0,14),ylim=(0,6.0));ax.axis('off')
    xs=[.15,3.65,7.15,10.65]
    titles=['Trial-level population','Within-study search','Selection mechanism','Published cross-section']
    leads=['Candidate specifications are\ngenerated at the trial level',
           r'Each study evaluates $K>1$ latent'+'\ncandidate specifications',
           'Researcher reports only the\nmost favorable outcome',
           'Observed literature consists of\nselected maxima across $N$ studies']
    for x,title,lead in zip(xs,titles,leads):
        ax.add_patch(FancyBboxPatch((x,1.0),3.25,4.4,boxstyle='round,pad=0.02,rounding_size=0.05',facecolor='white',edgecolor='black',linewidth=1.2))
        ax.text(x+1.625,5.07,title,ha='center',va='center',fontsize=12.5,fontweight='bold')
        ax.text(x+1.625,4.45,lead,ha='center',va='center',fontsize=10.2)
    def label(j,y,s,size=12):ax.text(xs[j]+1.625,y,s,ha='center',va='center',fontsize=size)
    label(0,3.2,r'$H_0:\ \widehat{SR}\sim F_0$'+'\n'+r'$H_1:\ \widehat{SR}\sim F_1$',13)
    label(0,2.43,r'$\widehat{SR}\sim\pi_0F_0+(1-\pi_0)F_1$',12)
    label(0,1.65,'Single-trial mixture used implicitly in\nempirical Bayes / frequency-based\ninference',9.4)
    label(1,3.1,r'$\widehat{SR}_1,\ \widehat{SR}_2,\ \ldots,\ \widehat{SR}_K$',12)
    label(1,1.65,'Different variable definitions,\nbreakpoints, lags, samples,\nportfolio rules, risk adjustments, etc.',9.4)
    label(2,3.45,r'$\Theta[\widehat{SR}_1,\ldots,\widehat{SR}_K]$',12)
    label(2,2.85,'Main case in this paper:',10)
    label(2,2.38,r'$\Theta=\max_{1\leq k\leq K}\widehat{SR}_k$',13)
    label(2,1.57,'Reported statistic is an order\nstatistic, not a trial-level draw',9.6)
    label(3,3.1,r'$\{\Theta_i\}_{i=1}^{N}$',14)
    label(3,1.65,'Cross-section depends on\n'+r'$(\pi_0,F_0,F_1,K,\Theta)$'+ '\nnot only on '+r'$(\pi_0,F_0,F_1)$',10)
    for x in xs[:-1]:ax.annotate('',xy=(x+3.48,3.2),xytext=(x+3.28,3.2),arrowprops={'arrowstyle':'->','lw':1.2})
    ax.text(1.5,.35,r'$K=1\ \Rightarrow$ standard single-trial mixture',fontsize=10.5)
    ax.text(5.55,.35,r'$K>1\ \Rightarrow$ selection-distorted experiment; FDR not identified without modeling $(K,\Theta)$',fontsize=10.1)
    fig.savefig(HERE/'figures/Figure_1.png',dpi=300,bbox_inches='tight');plt.close(fig)


def main():
    (HERE/'figures').mkdir(exist_ok=True)
    # This rebuilds descriptive fits and the retained illustrations directly from
    # regenerated sufficient statistics and model parameters.
    fdr_exhibits.main()
    for i in (2,3,5,7):
        shutil.copy2(ARCHIVE/f'figures/Figure_{i}.png',HERE/f'figures/Figure_{i}.png')
    schematic()
    example=json.loads((HERE/'results/investor_verification.json').read_text())['section_4_4']
    case_a,case_b=example['case_A'],example['case_B']
    def survival(x,pi,k):return -np.expm1(k*np.log(pi*norm.cdf(x)+(1-pi)*norm.cdf(x-.3)))
    c=example['cutoff']
    x=np.linspace(c,4.5,600)
    thresholds=np.arange(2.,4.01,.25)
    a=survival(thresholds,case_a['pi0'],case_a['K'])/survival(c,case_a['pi0'],case_a['K'])
    b=survival(thresholds,case_b['pi0'],case_b['K'])/survival(c,case_b['pi0'],case_b['K'])
    difference=abs(a-b)
    pd.DataFrame({'x':thresholds,'Case_A':a,'Case_B':b,'Diff':difference}).to_csv(
        HERE/'results/Table_2.csv',index=False)
    fig,ax=plt.subplots(figsize=(7.6,4.7))
    for case,label,color,style in [(case_a,'Case A','black','-'),(case_b,'Case B','red','--')]:
        pi,k=case['pi0'],case['K']
        ax.plot(x,survival(x,pi,k)/survival(c,pi,k),label=label,color=color,ls=style,lw=2)
    ax.set(xlabel=r'Reported statistic $x$',ylabel=rf'$P[X\geq x\mid X\geq {c:.2f}]$',
           xlim=(c,4.5),ylim=(0,1.02))
    ax.legend(frameon=False)
    note=(rf"Case A: $K={case_a['K']}$, $\pi_0={case_a['pi0']:.2f}$, "
          rf"$\pi_{{0,K}}={case_a['family_null_prevalence']:.3f}$, "
          rf"$\mathrm{{FDR}}\approx{case_a['family_FDR']:.3f}$"+"\n"
          + rf"Case B: $K'={case_b['K']}$, $\pi'_0={case_b['pi0']:.2f}$, "
          rf"$\mathrm{{FDR}}\approx{case_b['FDR']:.3f}$"+"\n"
          + rf"$\max(|\mathrm{{diff}}|)\approx {difference.max():.3f}$")
    ax.text(.98,.73,note,transform=ax.transAxes,ha='right',va='top',fontsize=8.5,
            multialignment='left',
            bbox={'boxstyle':'round,pad=.3','facecolor':'white','edgecolor':'black'})
    fig.tight_layout();fig.savefig(HERE/'figures/Figure_4.png',dpi=300,bbox_inches='tight');plt.close(fig)
    shutil.copy2(ENGINE/'static_inputs/Table_1.csv',HERE/'results/Table_1.csv')
    e=json.loads((ARCHIVE/'exhibit_data.json').read_text())
    forecast_rows=e['Table 4']['Panel B']
    forecast_table=pd.DataFrame(forecast_rows[1:],columns=forecast_rows[0])
    forecast_table['Forecast model']=forecast_table['Forecast model'].replace(
        {'Search free null':'Search, free null scale'})
    forecast_table.to_csv(HERE/'results/Table_4_Panel_B.csv',index=False)
    directional=json.loads((HERE/'results/one_sided_summary.json').read_text())
    portfolio=directional['portfolio_validation']
    groups=['All predictors','Retained predictors','Excluded predictors']
    counts=[portfolio['retained_N']+portfolio['excluded_N'],
            portfolio['retained_N'],portfolio['excluded_N']]
    pd.DataFrame({
        'Portfolio':groups,'Predictors':counts,'Mean scaled return':portfolio['mean_returns'],
        'Annualized SR':portfolio['annualized_SRs'],
    }).to_csv(HERE/'results/Table_4_Panel_C.csv',index=False)
    alpha=.05;beta=.9;pi=.9;k=5
    prior=pi**k;af=1-(1-alpha)**k
    bf=((pi*(1-alpha)+(1-pi)*beta)**k-(pi*(1-alpha))**k)/(1-prior)
    fdr=prior*af/(prior*af+(1-prior)*(1-bf))
    (HERE/'results/section_5_illustration.json').write_text(json.dumps(dict(alpha=alpha,beta=beta,pi0=pi,K=k,family_null_prevalence=prior,family_alpha=af,family_beta=bf,family_FDR=fdr),indent=2))
    # Last, overwrite the changed probabilities and figures with the corrected
    # directional one-sided outputs. The legacy exhibit builder is never the
    # final source for Tables 3 or 4 Panel A or Figure 6.
    runpy.run_path(str(ENGINE/'build_exhibits.py'),run_name='__main__')
    print('Built Figures 1–8 and Tables 1–7 (including all three Table 4 panels).')


if __name__=='__main__':main()
