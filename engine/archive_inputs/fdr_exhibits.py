"""Build manuscript exhibits directly from audited numerical outputs."""
from pathlib import Path
import json,runpy,os
import numpy as np
import pandas as pd
from scipy.stats import norm
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.mixture import GaussianMixture

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'figures';OUT.mkdir(exist_ok=True)
RESULTS=ROOT/'results'
SOURCE=ROOT
plt.rcParams.update({'font.family':'serif','font.size':11,'axes.labelsize':11,'legend.fontsize':9,'mathtext.fontset':'dejavuserif'})

LITERATURE=[
 ['Chen and Zimmermann (2020)','Publication-bias shrinkage and published-predictor FDR','Dispersion relative to sampling noise under a publication model','Different target from a latent candidate base rate; assess its own restrictions'],
 ['Jensen, Kelly and Pedersen (2023)','Factor replication and posterior alphas','Theory-motivated hierarchy, themes, and international validation','Continuous prior and replication objects differ from a point-null candidate mixture'],
 ['Chinco, Neuhierl and Weber (2021)','Predictor-level anomaly base rate','Penalized-regression prior mapping and subsequent trading evidence','Not an estimate of hidden within-study trial prevalence or count'],
 ['Chen (2026)','Upper bounds on FDR and null prevalence','Calibrated null, documented candidate sets, and transfer assumptions','Bounds need not point-identify all structural parameters'],
 ['Chen, Lopez-Lira and Zimmermann (2025)','Later performance of mined and reviewed predictors','Disclosed systematic mining and post-sample returns','Observed search and validation supply relevant additional information'],
 ['Chen and Dim (2025)','Systematic candidate generation and portfolio prediction','Empirical Bayes and post-sample portfolio evaluation','Predictive value differs from an exact-null prevalence'],
 ['This paper','Family-level and selected-candidate FDR under a search model','Known sampling null, heterogeneous search budgets, and chronological validation','Selected null strategies can win despite genuine factors in the opportunity set']
]

def save(fig,n):
 fig.savefig(OUT/f'Figure_{n}.png',dpi=300,bbox_inches='tight');plt.close(fig)

def main():
 st=pd.read_csv(RESULTS/'predictor_discovery_statistics.csv');tb=pd.read_csv(RESULTS/'table3_fixed_null.csv');summary=json.loads((RESULTS/'summary.json').read_text());b=pd.read_csv(RESULTS/'bootstrap_by_K.csv')
 bse=b.groupby('K').winner_FDR.std()
 table3=[]
 for r in tb.itertuples():
  table3.append([r.K,r.pi0,r.delta1,r.tau1,r.delta_loglik,r.family_FDR,r.winner_FDR,float(bse.loc[r.K])])
 # Original examples retain their density and probability calculations; only typography changes.
 for n,file in [(1,'code_figure_1.py'),(2,'code_figure_2_fixed.py'),(3,'code_figure_3_fixed.py')]:
  old=os.getcwd();os.chdir(OUT)
  try:runpy.run_path(str(SOURCE/file),run_name='__main__')
  finally:os.chdir(old)
 # Tail example and no-search control.
 def survival(x,pi,k):return 1-(pi*norm.cdf(x)+(1-pi)*norm.cdf(x-.3))**k
 xx=np.arange(2.,4.01,.25);c=1.96
 A=survival(xx,.95,10)/survival(c,.95,10);B=survival(xx,.15,1)/survival(c,.15,1);C=survival(xx,.95,1)/survival(c,.95,1)
 tail=pd.DataFrame({'x':xx,'Case_A_K10':A,'Case_B_K1':B,'A_vs_B':abs(A-B),'Case_A_K1':C,'control_vs_B':abs(C-B)})
 tail.to_csv(RESULTS/'table2_tail_control.csv',index=False)
 x=np.linspace(c,4.5,600);fig,ax=plt.subplots(figsize=(7.6,4.7))
 for pi,k,label,color,style in [(.95,10,'Case A  K = 10','black','-'),(.15,1,'Case B  K = 1','#b22222','--'),(.95,1,'Case A control  K = 1','#1f77b4',':')]:
  ax.plot(x,survival(x,pi,k)/survival(c,pi,k),label=label,color=color,ls=style,lw=2)
 ax.set(xlabel='Reported statistic',ylabel=r'$P(X\geq x\mid X\geq1.96)$',ylim=(0,1.02));ax.legend(frameon=False);fig.tight_layout();save(fig,4)
 # Descriptive two-component fit to discovery-window data, without structural component labels.
 gm=GaussianMixture(n_components=2,n_init=50,random_state=1).fit(st.x.to_numpy()[:,None]);x=np.linspace(-.20,1.02,1000)
 fig,ax=plt.subplots(figsize=(7.6,4.7));ax.hist(st.x,bins=25,density=True,color='#6aaf6a',alpha=.45,label='Discovery-window statistics')
 for j in np.argsort(gm.means_[:,0]):
  ax.plot(x,gm.weights_[j]*norm.pdf(x,gm.means_[j,0],np.sqrt(gm.covariances_[j,0,0])),lw=1.6)
 ax.plot(x,np.exp(gm.score_samples(x[:,None])),color='#246b24',ls='--',lw=2,label='Descriptive two-Gaussian fit')
 ax.set(xlabel='Raw monthly Sharpe ratio',ylabel='Density');ax.legend(frameon=False);fig.tight_layout();save(fig,5)
 # Selected-candidate probabilities with heterogeneous geometric search budgets.
 selected=json.loads((RESULTS/'selected_summary.json').read_text());primary=selected['primary']
 pi=primary['pi0'];mu=primary['delta1'];tau=primary['tau1'];p=primary['p'];s=st.se.to_numpy();z=np.linspace(-3,12,1600)
 F0=norm.cdf(z);f0=norm.pdf(z);sig=np.sqrt(1+(tau/s[:,None])**2)
 F1=norm.cdf((z[None,:]-mu/s[:,None])/sig);f1=norm.pdf((z[None,:]-mu/s[:,None])/sig)/sig
 G=pi*F0[None,:]+(1-pi)*F1;g=pi*f0[None,:]+(1-pi)*f1
 derivative=p/(1-(1-p)*G)**2
 total=np.mean(derivative*g,axis=0);null=np.mean(derivative*pi*f0[None,:],axis=0);alt=total-null
 fig,ax=plt.subplots(figsize=(7.6,4.7));ax.plot(z,null,label='Selected null candidate weighted density',lw=2);ax.plot(z,-alt,label='Selected non-null candidate weighted density (inverted)',lw=2)
 mask=z>=1.95996398454;ax.fill_between(z[mask],0,null[mask],alpha=.3);ax.fill_between(z[mask],0,-alt[mask],alpha=.2);ax.axvline(1.95996398454,ls='--',color='black',lw=1.2);ax.axhline(0,color='black',lw=.6)
 ax.set(xlabel='Predictor-specific studentized statistic',ylabel='Weighted density',xlim=(-2,12));ax.legend(frameon=False,loc='upper right');fig.tight_layout();save(fig,6)
 # Average conditional densities, retaining each predictor's own sampling error.
 x=np.linspace(-.20,1.02,1300);se=s[:,None];ss=np.sqrt(se**2+tau**2);G=pi*norm.cdf(x[None,:]/se)+(1-pi)*norm.cdf((x[None,:]-mu)/ss);g=pi*norm.pdf(x[None,:]/se)/se+(1-pi)*norm.pdf((x[None,:]-mu)/ss)/ss
 dens=np.mean(p*g/(1-(1-p)*G)**2,axis=0)
 fixed=tb.loc[tb.loglik.idxmax()];K=int(fixed.K);pif=fixed.pi0;muf=fixed.delta1;tauf=fixed.tau1;ssfixed=np.sqrt(se**2+tauf**2)
 Gfixed=pif*norm.cdf(x[None,:]/se)+(1-pif)*norm.cdf((x[None,:]-muf)/ssfixed);gfixed=pif*norm.pdf(x[None,:]/se)/se+(1-pif)*norm.pdf((x[None,:]-muf)/ssfixed)/ssfixed
 fixed_density=np.mean(K*Gfixed**(K-1)*gfixed,axis=0)
 flex=summary['flexible_single'];grid=np.array(flex['support']);w=np.array(flex['weights']);fd=np.mean(np.sum(w[None,:,None]*norm.pdf((x[None,None,:]-grid[None,:,None])/se[:,None,:])/se[:,None,:],axis=1),axis=0)
 fig,ax=plt.subplots(figsize=(7.6,4.7));ax.hist(st.x,bins=25,density=True,color='#6aaf6a',alpha=.35,label='Discovery-window statistics');ax.plot(x,dens,color='#1b5e20',lw=2,label='Heterogeneous search budgets');ax.plot(x,fixed_density,color='#1f77b4',ls=':',lw=2,label=f'Common search count  K = {K}');ax.plot(x,fd,color='#b22222',ls='--',lw=2,label='Flexible single-trial model');ax.set(xlabel='Raw monthly Sharpe ratio',ylabel='Density');ax.legend(frameon=False);fig.tight_layout();save(fig,7)
 a=pd.read_csv(RESULTS/'selected_sampling_sensitivity.csv')
 pA=[]
 for r in a.itertuples():
  pA.append([r.method,r.N,r.mean_K,r.pi0,r.winner_FDR])
 pB=[]
 for label in ['Heterogeneous search','Single fixed null','Flexible single trial','Search free null']:
  z=selected['validation'][label];pB.append([label,z['mean_forecast'],z['MSE']])
 z=summary['validation']['Search fixed null'];pB.insert(1,['Common count, fixed null',z['mean_forecast'],z['MSE']])
 pv=selected['portfolio_validation'];pC=[[label,n,pv['mean_returns'][i],pv['annualized_SRs'][i]] for i,(label,n) in enumerate([('All predictors',161),('Retained predictors',pv['retained_N']),('Excluded predictors',pv['excluded_N'])])]
 t3=[]
 for label,r in [('Common count, K = 1',tb.iloc[0]),('Common count, K = 6',tb.loc[tb.loglik.idxmax()])]:t3.append([label,float(r.K),r.pi0,r.loglik,r.family_FDR,r.winner_FDR])
 labels=['Heterogeneous, Gaussian','Heterogeneous, positive effects','Sparse genuine, Gaussian','Sparse genuine, positive effects']
 for label,r in zip(labels,selected['models']):t3.append([label,r['mean_K'],r['pi0'],r['loglik'],r['family_FDR'],r['winner_FDR']])
 workbook={'Table 1':[['Study','Object estimated','Evidence and assumptions','Scope of comparison']]+LITERATURE,'Table 2':[tail.columns.tolist()]+tail.values.tolist(),'Table 3':[['Model','Mean K','Null prevalence','Log likelihood','Family FDR','Selected FDR']]+t3,'Table 4':{'Panel A':[['Sampling model','N','Mean K','pi0','Selected FDR']]+pA,'Panel B':[['Forecast model','Mean forecast','MSE']]+pB,'Panel C':[['Gross portfolio','Predictors','Mean on original-volatility scale','Annualized SR']]+pC}}
 (ROOT/'exhibit_data.json').write_text(json.dumps(workbook,ensure_ascii=False,indent=2))
 print('Built all seven figures and four table datasets')

if __name__=='__main__':main()
