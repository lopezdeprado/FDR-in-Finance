"""Selected-candidate FDR with a calibrated sampling null and heterogeneous search.

K has support 1,2,... and is independent of candidate effects conditional on a study.
The geometric count is a maintained budget model, not an observed trial archive.
`iid` independently draws candidate statuses. `sparse` permits at most one genuine
candidate, whose presence does not guarantee that it is the selected winner.
"""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import argparse,json
import numpy as np
import pandas as pd
from scipy.special import expit,log_ndtr
from scipy.optimize import minimize,differential_evolution
from scipy.stats import norm
from numpy.polynomial.legendre import leggauss
import fdr_model as base

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results'

def primitive(th,x,s,alternative='normal'):
    pi=expit(th[0]);mu=th[1];tau=np.exp(th[2])
    a0=log_ndtr(x/s);b0=log_ndtr(-x/s);d0=norm.logpdf(x/s)-np.log(s)
    if alternative=='normal':
        omega=np.hypot(s,tau);z=(x-mu)/omega
        a1=log_ndtr(z);b1=log_ndtr(-z);d1=norm.logpdf(z)-np.log(omega)
    else:
        # theta=mu+Exp(mean=tau). Evaluate the Normal-exponential convolution
        # in log space; the survival identity avoids subtracting a CDF from 1.
        z=(x-mu)/s;A=log_ndtr(z)
        B=-(x-mu)/tau+s*s/(2*tau*tau)+log_ndtr(z-s/tau)
        a1=A+np.log(-np.expm1(np.minimum(B-A,-1e-14)))
        b1=np.logaddexp(log_ndtr(-z),B)
        d1=-np.log(tau)-(x-mu)/tau+s*s/(2*tau*tau)+log_ndtr(z-s/tau)
    a=np.logaddexp(np.log(pi)+a0,np.log1p(-pi)+a1)
    b=np.logaddexp(np.log(pi)+b0,np.log1p(-pi)+b1)
    d=np.logaddexp(np.log(pi)+d0,np.log1p(-pi)+d1)
    return a,b,d,a0,b0,d0,a1,b1,d1

def geometric_pgf(th,a,b):
    p=expit(th[3]);q=1-p
    ld=np.logaddexp(np.log(p),np.log(q)+b)
    return np.log(p)+a-ld,np.log(p)-2*ld

def distribution(th,x,s,kind='iid',alternative='normal'):
    a,b,d,a0,b0,d0,a1,b1,d1=primitive(th,x,s,alternative)
    pi=expit(th[0]);p=expit(th[3]);q=1-p
    if kind=='iid':
        lF,lHp=geometric_pgf(th,a,b)
        ln0=np.log(pi)+d0+lHp;ln1=np.log1p(-pi)+d1+lHp
    else:
        ld=np.logaddexp(np.log(p),np.log(q)+b0)
        lF=np.log(p)+a-ld
        ln0=np.log(p)+d0-2*ld+np.logaddexp(np.log(pi),np.log1p(-pi)+np.log(q)+a1)
        ln1=np.log1p(-pi)+np.log(p)+d1-ld
    return lF,np.logaddexp(ln0,ln1),ln0,ln1

def fit(st,kind='iid',alternative='normal',scale=1.,thorough=True,warm=None):
    x=st.x.to_numpy();s=st.se.to_numpy()*scale
    def obj(th):
        value=-float(np.sum(distribution(th,x,s,kind,alternative)[1]))
        return value if np.isfinite(value) else 1e100
    bounds=[(-18,18),(0,max(1.5,float(x.max())*2)),(-7,.5),(-16,8)]
    points=[] if warm is None else [np.asarray(warm)]
    if thorough:
        r=differential_evolution(obj,bounds,seed=20261114,popsize=14,maxiter=220,tol=1e-10,polish=True)
        points.append(r.x)
        starts=[(.1,3),(.7,30),(.99,300),(.99,3000),(.97,100)]
    else:starts=[(.97,100),(.7,30),(.1,3)]
    for pi,mean in starts:points.append(np.array([np.log(pi/(1-pi)),0.,np.log(.2),-np.log(mean-1)]))
    opts=[minimize(obj,t,bounds=bounds,method='L-BFGS-B',options={'maxiter':1500,'ftol':1e-12}) for t in points]
    r=min(opts,key=lambda q:q.fun)
    if not np.isfinite(r.fun) or r.fun>=1e99:raise RuntimeError('No finite selected-model optimum')
    r.kind=kind;r.alternative=alternative;r.scale=scale
    return r

def measures(st,r,nodes=192):
    th=r.x;kind=r.kind;alt=r.alternative;scale=r.scale
    pi=expit(th[0]);p=expit(th[3]);mu=th[1];tau=np.exp(th[2])
    s=st.se.to_numpy()*scale;c=base.ZCRIT*st.se.to_numpy()
    den=np.mean(-np.expm1(distribution(th,c,s,kind,alt)[0]))
    a,b,d,a0,b0,d0,a1,b1,d1=primitive(th,c,s,alt)
    if kind=='iid':
        H=lambda t:p*t/(1-(1-p)*t)
        family=np.mean(H(pi)-H(pi*np.exp(a0)))/den
    else:
        H0=np.exp(geometric_pgf(th,a0,b0)[0]);family=pi*np.mean(1-H0)/den
    u,v=leggauss(nodes);start=c/s
    z=start[:,None]+(u+1)*(12-start[:,None])/2;w=v*(12-start[:,None])/2
    xx=z*s[:,None]
    lF,lf,ln0,ln1=distribution(th,xx,s[:,None],kind,alt)
    winner=np.mean(np.sum(np.exp(ln0)*s[:,None]*w,axis=1))/den
    lF,lf,ln0,ln1=distribution(th,st.x.to_numpy(),s,kind,alt)
    post=np.exp(ln0-lf)
    if alt=='normal':
        postmean=mu+tau*tau/(tau*tau+s*s)*(st.x.to_numpy()-mu)
        # Directional winner includes continuous nonzero effects <= 0.
        pm=mu+tau*tau/(tau*tau+s[:,None]**2)*(xx-mu)
        ps=s[:,None]*tau/np.hypot(s[:,None],tau)
        directional=winner+np.mean(np.sum(np.exp(distribution(th,xx,s[:,None],kind,alt)[3])*norm.cdf(-pm/ps)*s[:,None]*w,axis=1))/den
    else:
        a=st.x.to_numpy()-s*s/tau;zz=(a-mu)/s
        postmean=a+s*np.exp(norm.logpdf(zz)-log_ndtr(zz));directional=winner
    prediction=(1-post)*postmean
    row={'model':kind+'_'+alt,'null_scale':scale,'pi0':float(pi),'delta1':float(mu),'tau1':float(tau),'p':float(p),'mean_K':float(1/p),'loglik':float(-r.fun),'family_FDR':float(family),'winner_FDR':float(winner),'directional_winner_FDR':float(directional),'discovery_probability':float(den),'mean_posterior_null':float(post.mean()),'parameters':th.tolist()}
    if winner+1e-9<family or directional+1e-9<winner:raise AssertionError('Null-event containment failed')
    return row,pd.DataFrame({'predictor':st.predictor,'posterior_null_winner':post,'forecast_SR':prediction})

def _bootstrap(args):
    b,ins,warm=args
    rng=np.random.default_rng(np.random.SeedSequence(13062026,spawn_key=(b,)))
    ix=base.stationary_indices(len(ins),rng)
    st=base.statistics(ins.iloc[ix].reset_index(drop=True),minobs=12)
    r=fit(st,thorough=False,warm=warm);row,_=measures(st,r,nodes=96)
    row['replicate']=b;return row

def _parametric_bootstrap(args):
    b,st,warm=args
    rng=np.random.default_rng(np.random.SeedSequence(20261119,spawn_key=(b,)))
    pi=expit(warm[0]);mu=warm[1];tau=np.exp(warm[2]);p=expit(warm[3])
    k=rng.geometric(p,len(st));idx=np.repeat(np.arange(len(st)),k);starts=np.r_[0,np.cumsum(k)[:-1]]
    theta=rng.normal(mu,tau,len(idx));theta[rng.random(len(idx))<pi]=0
    x=theta+st.se.to_numpy()[idx]*rng.normal(size=len(idx))
    ss=st.copy();ss['x']=np.maximum.reduceat(x,starts)
    r=fit(ss,thorough=False,warm=warm);row,_=measures(ss,r,nodes=96)
    row['replicate']=b;return row

def probability_check(st,r,studies=200000):
    # Directly generate the entire candidate archive in batches. This is a
    # numerical verification, not evidence about actual undisclosed trials.
    rng=np.random.default_rng(20261118);pi=expit(r.x[0]);mu=r.x[1];tau=np.exp(r.x[2]);p=expit(r.x[3]);counts=np.zeros(3,int)
    for lo in range(0,studies,1000):
        n=min(1000,studies-lo);se=rng.choice(st.se.to_numpy(),n)*r.scale;k=rng.geometric(p,n)
        starts=np.r_[0,np.cumsum(k)[:-1]];idx=np.repeat(np.arange(n),k)
        null=rng.random(len(idx))<pi;effect=rng.normal(mu,tau,len(idx));effect[null]=0
        x=effect+se[idx]*rng.normal(size=len(idx));maximum=np.maximum.reduceat(x,starts)
        null_win=np.logical_or.reduceat(null&(x==maximum[idx]),starts)
        all_null=np.logical_and.reduceat(null,starts)
        discovered=maximum>=base.ZCRIT*se/r.scale
        counts+=np.array([discovered.sum(),(discovered&null_win).sum(),(discovered&all_null).sum()])
    exact,_=measures(st,r);est=counts[1:]/counts[0]
    se=np.sqrt(est*(1-est)/counts[0])
    target=np.array([exact['winner_FDR'],exact['family_FDR']])
    if np.any(np.abs(est-target)>6*se+1e-5):raise AssertionError(('Archive simulation disagrees with integrals',est,target))
    return {'studies':studies,'discoveries':int(counts[0]),'selected_FDR':float(est[0]),'family_FDR':float(est[1]),'Monte_Carlo_SE':se.tolist(),'exact_selected_FDR':exact['winner_FDR'],'exact_family_FDR':exact['family_FDR']}

def main(bootstrap=399,workers=6):
    st=pd.read_csv(OUT/'predictor_discovery_statistics.csv')
    panel=pd.read_csv(base.DATA,index_col=0);panel.index=pd.to_datetime(panel.index)
    meta=pd.read_csv(base.META).set_index('Acronym').loc[panel.columns]
    ins=panel.copy()
    for name in panel:
        ins.loc[(panel.index.year<int(meta.loc[name,'SampleStartYear']))|(panel.index.year>int(meta.loc[name,'SampleEndYear'])),name]=np.nan
    fits={};rows=[]
    for kind,alt in [('iid','normal'),('iid','exponential'),('sparse','normal'),('sparse','exponential')]:
        r=fit(st,kind,alt);row,post=measures(st,r);fits[(kind,alt)]=r;rows.append(row)
        post.to_csv(OUT/f'selected_posteriors_{kind}_{alt}.csv',index=False)
        print('SELECTED MODEL',json.dumps(row),flush=True)
    primary=fits[('iid','normal')];best=rows[0]
    pd.DataFrame(rows).to_json(OUT/'selected_model_comparisons.json',orient='records',indent=2)
    sensitivities=[]
    inflation=json.loads((OUT/'summary.json').read_text())['null_calibration']['pooled_z_sd']
    for method,lag,scale in [('AR(1)',0,1.),('AR(1), bootstrap scale',0,inflation),('HAC, lag 6',6,1.),('HAC, lag 12',12,1.),('HAC, lag 24',24,1.)]:
        ss=st if not lag else base.statistics(ins,'hac',lag)
        r=primary if method=='AR(1)' else fit(ss,scale=scale)
        row,_=measures(ss,r);row.update(method=method,N=len(ss));sensitivities.append(row)
    pd.DataFrame(sensitivities).to_csv(OUT/'selected_sampling_sensitivity.csv',index=False)
    cohort=st.loc[(st.Year<=2009)&(st.SampleEndYear<=2009)].copy()
    tr=fit(cohort);train,post=measures(cohort,tr)
    val=pd.read_csv(OUT/'chronological_validation.csv')
    val=val.drop(columns=['posterior_null_winner','forecast_SR']).merge(post,on='predictor',validate='one_to_one')
    val.to_csv(OUT/'selected_chronological_validation.csv',index=False)
    y=panel.loc[panel.index.year>=2010,val.predictor].to_numpy()/val.return_sd.to_numpy()[None,:]
    holdout=[];rng=np.random.default_rng(931641)
    keep=val.posterior_null_winner.to_numpy()<val.posterior_null_winner.quantile(.75)
    portfolios=np.column_stack([np.nanmean(y,axis=1),np.nanmean(y[:,keep],axis=1),np.nanmean(y[:,~keep],axis=1)])
    validation={'N':len(val),'mean_observed':float(val.holdout_SR.mean())}
    for label,col in [('Heterogeneous search','forecast_SR'),('Single fixed null','forecast_single'),('Flexible single trial','forecast_flexible'),('Search free null','forecast_free')]:
        validation[label]={'mean_forecast':float(val[col].mean()),'MSE':float(np.mean((val[col]-val.holdout_SR)**2))}
    for b in range(399):
        ix=base.stationary_indices(len(y),rng);yy=np.nanmean(y[ix],axis=0);ports=portfolios[ix]
        holdout.append([np.mean((val.forecast_SR-yy)**2)-np.mean((val.forecast_single-yy)**2),np.mean((val.forecast_SR-yy)**2)-np.mean((val.forecast_flexible-yy)**2),np.sqrt(12)*(ports[:,1].mean()/ports[:,1].std(ddof=1)-ports[:,0].mean()/ports[:,0].std(ddof=1))])
    holdout=np.array(holdout)
    portfolio={'retained_N':int(keep.sum()),'excluded_N':int((~keep).sum()),'mean_returns':portfolios.mean(axis=0).tolist(),'annualized_SRs':(np.sqrt(12)*portfolios.mean(axis=0)/portfolios.std(axis=0,ddof=1)).tolist(),'SR_gain_interval':np.quantile(holdout[:,2],[.025,.975]).tolist()}
    validation['MSE_minus_single_interval']=np.quantile(holdout[:,0],[.025,.975]).tolist();validation['MSE_minus_flexible_interval']=np.quantile(holdout[:,1],[.025,.975]).tolist()
    btab=None;ptab=None
    if bootstrap:
        br=[]
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for i,row in enumerate(pool.map(_bootstrap,[(b,ins,primary.x) for b in range(bootstrap)],chunksize=1)):
                br.append(row)
                if (i+1)%20==0:print('SELECTED BOOTSTRAP',i+1,'/',bootstrap,flush=True)
        btab=pd.DataFrame(br);btab.to_csv(OUT/'selected_bootstrap.csv',index=False)
        pr=[]
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for i,row in enumerate(pool.map(_parametric_bootstrap,[(b,st,primary.x) for b in range(bootstrap)],chunksize=1)):
                pr.append(row)
                if (i+1)%20==0:print('SELECTED PARAMETRIC BOOTSTRAP',i+1,'/',bootstrap,flush=True)
        ptab=pd.DataFrame(pr);ptab.to_csv(OUT/'selected_parametric_bootstrap.csv',index=False)
    # Consistent change of units must leave both the likelihood and FDR unchanged.
    transformed=st.copy();transformed['x']=st.x/st.se;transformed['se']=1.
    # Transform the effect distribution predictor by predictor rather than imposing
    # a new common effect prior on studentized statistics.
    a,b,d,*_=primitive(primary.x,st.x.to_numpy(),st.se.to_numpy())
    raw=np.sum(d+geometric_pgf(primary.x,a,b)[1])
    pi=expit(primary.x[0]);mu=primary.x[1];tau=np.exp(primary.x[2]);se=st.se.to_numpy();z=st.x.to_numpy()/se;omega=np.sqrt(1+(tau/se)**2)
    za=(z-mu/se)/omega
    ast=np.logaddexp(np.log(pi)+log_ndtr(z),np.log1p(-pi)+log_ndtr(za))
    bst=np.logaddexp(np.log(pi)+log_ndtr(-z),np.log1p(-pi)+log_ndtr(-za))
    dst=np.logaddexp(np.log(pi)+norm.logpdf(z),np.log1p(-pi)+norm.logpdf(za)-np.log(omega))
    standardized=np.sum(dst+geometric_pgf(primary.x,ast,bst)[1])
    invariance=float(abs(standardized-raw-np.log(st.se).sum()))
    if invariance>1e-9:raise AssertionError('Studentization failed')
    check=probability_check(st,primary)
    doubled,_=measures(st,primary,nodes=384)
    quad_error=abs(doubled['winner_FDR']-best['winner_FDR'])
    if quad_error>1e-8:raise AssertionError('Quadrature did not converge')
    summary={'primary':best,'models':rows,'sampling_sensitivity':sensitivities,'training':train,'validation':validation,'portfolio_validation':portfolio,'calendar_stability':None if btab is None else {'replications':bootstrap,'mean_block_months':12,'winner_FDR_interval':btab.winner_FDR.quantile([.025,.975]).tolist(),'family_FDR_interval':btab.family_FDR.quantile([.025,.975]).tolist(),'mean_K_interval':btab.mean_K.quantile([.025,.975]).tolist()},'bootstrap':None if ptab is None else {'replications':bootstrap,'type':'parametric complete candidate archives; independent studies; fixed sampling errors','winner_FDR_interval':ptab.winner_FDR.quantile([.025,.975]).tolist(),'family_FDR_interval':ptab.family_FDR.quantile([.025,.975]).tolist(),'mean_K_interval':ptab.mean_K.quantile([.025,.975]).tolist()},'verification':{'direct_candidate_archive':check,'unit_transformation_error':invariance,'quadrature_error':quad_error,'null_scale_fixed':1.,'alternative_mean_floor':0.}}
    (OUT/'selected_summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False))
    print('SELECTED SUMMARY',json.dumps(summary,indent=2),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--bootstrap',type=int,default=399);parser.add_argument('--workers',type=int,default=6);args=parser.parse_args();main(args.bootstrap,args.workers)
