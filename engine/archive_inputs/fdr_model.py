"""Auditable re-estimation of the supplied FDR study. All random seeds are fixed."""
from pathlib import Path
import argparse, json, hashlib
import numpy as np
import pandas as pd
from scipy.optimize import minimize, differential_evolution
from scipy.special import expit, log_ndtr
from scipy.stats import norm
from numpy.polynomial.legendre import leggauss

ROOT = Path(__file__).resolve().parent
DATA = ROOT/'PredictorLSretWide.csv'
META = ROOT/'SignalDoc.csv'
OUT = ROOT/'results'
OUT.mkdir(exist_ok=True)
KGRID = range(1,11)
ZCRIT = norm.ppf(.975)  # positive tail of the conventional two-sided 5% cutoff

def statistics(panel, method='ar1', lag=12, minobs=36):
    rows=[]
    for name in panel.columns:
        x=panel[name].dropna().to_numpy(float)
        T=len(x)
        if T<minobs: continue
        sd=x.std(ddof=1)
        if not np.isfinite(sd) or sd<=0: continue
        v=x-x.mean(); rho=np.dot(v[:-1],v[1:])/np.sqrt(np.dot(v[:-1],v[:-1])*np.dot(v[1:],v[1:]))
        rho=float(np.clip(rho,-.99,.99))
        if method=='ar1': se=np.sqrt((1+rho)/((1-rho)*T))
        else:
            gamma0=np.dot(v,v)/T
            lrv=gamma0+2*sum((1-j/(lag+1))*np.dot(v[j:],v[:-j])/T for j in range(1,min(lag,T-1)+1))
            se=np.sqrt(max(lrv,1e-12)/T)/sd
        rows.append([name,T,x.mean()/sd,se,rho,sd,x.mean()])
    return pd.DataFrame(rows,columns=['predictor','T','x','se','rho','return_sd','return_mean'])

def params(th,free=False):
    pi=expit(th[0]); mu=th[1]; tau=np.exp(th[2]); scale=np.exp(th[3]) if free else 1.
    return pi,mu,tau,scale

def parts(th, x, se, free=False):
    pi,mu,tau,scale=params(th,free); s0=se*scale; s1=np.sqrt(s0*s0+tau*tau)
    z0=x/s0; z1=(x-mu)/s1
    lF=np.logaddexp(np.log(pi)+log_ndtr(z0),np.log1p(-pi)+log_ndtr(z1))
    lf0=norm.logpdf(z0)-np.log(s0); lf1=norm.logpdf(z1)-np.log(s1)
    lf=np.logaddexp(np.log(pi)+lf0,np.log1p(-pi)+lf1)
    return lF,lf,lf0,lf1

def fit(stats,k,free=False,starts=None,thorough=True,mean_floor=0.):
    x=stats.x.to_numpy();se=stats.se.to_numpy()
    def obj(th):
        lF,lf,*_=parts(th,x,se,free)
        return -float(np.sum(np.log(k)+(k-1)*lF+lf))
    bounds=[(-18,18),(mean_floor, max(1.,x.max()*2)),(-12,np.log(max(1.,np.std(x)*2)))]
    if free:bounds.append((-6,3))
    points=[] if starts is None else [np.asarray(a) for a in starts]
    if thorough:
        for pi in [.01,.3,.8,.97]:
            for mu in [.01,.08,.18,.35]:
                points.append(np.array([np.log(pi/(1-pi)),mu,np.log(.08)]+([0.] if free else [])))
    if not points:points=[np.array([0.,.1,np.log(.1)]+([0.] if free else []))]
    results=[minimize(obj,t,bounds=bounds,method='L-BFGS-B',options={'maxiter':800,'ftol':1e-11,'gtol':1e-6}) for t in points]
    best=min(results,key=lambda r:r.fun)
    if thorough:
        de=differential_evolution(obj,bounds,seed=62600+k,maxiter=60,popsize=10,tol=1e-8,polish=True)
        if de.fun<best.fun:best=de
    best.k=k;best.free=free
    return best

def measures(stats,result):
    k=result.k;pi,mu,tau,scale=params(result.x,result.free);se=stats.se.to_numpy()
    cutoff_se=stats['cutoff_se'].to_numpy() if 'cutoff_se' in stats else se
    c=ZCRIT*cutoff_se;s0=scale*se;s1=np.sqrt(s0*s0+tau*tau)
    F0=norm.cdf(c/s0);F1=norm.cdf((c-mu)/s1);H=pi*F0+(1-pi)*F1
    den=np.mean(-np.expm1(k*np.log(H)))
    family=pi**k*np.mean(-np.expm1(k*np.log(F0)))/den
    nodes,weights=leggauss(96)
    # Integrate each predictor in units of its own (possibly inflated) null scale.
    zstart=c/s0;zz=zstart[:,None]+(nodes[None,:]+1)*(12-zstart[:,None])/2
    ww=weights[None,:]*(12-zstart[:,None])/2
    Hq=pi*norm.cdf(zz)+(1-pi)*norm.cdf((zz*s0[:,None]-mu)/s1[:,None])
    winner=k*pi*np.mean(np.sum(ww*norm.pdf(zz)*Hq**(k-1),axis=1))/den
    lF,lf,lf0,lf1=parts(result.x,stats.x.to_numpy(),se,result.free)
    p0=np.exp(np.log(pi)+lf0-lf)
    p_all=p0*np.exp((k-1)*(np.log(pi)+log_ndtr(stats.x.to_numpy()/s0)-lF))
    # Gaussian latent-effect posterior for the selected candidate; selection cancels given its value.
    shrink=(tau*tau)/(tau*tau+s0*s0)
    pred=(1-p0)*(mu+shrink*(stats.x.to_numpy()-mu))
    row={'K':k,'pi0':pi,'delta1':mu,'tau1':tau,'null_scale':scale,'loglik':-result.fun,'family_FDR':family,'winner_FDR':winner,'expected_discovery_rate':den}
    return row,pd.DataFrame({'predictor':stats.predictor,'posterior_null_winner':p0,'posterior_all_null':p_all,'forecast_SR':pred})

def profile(stats,free=False,thorough=True,warm=None):
    fits=[];rows=[]
    for k in KGRID:
        starts=None if warm is None else [warm[k-1].x]
        if warm is not None:
            starts += [np.array([a,max(0.,float(stats.x.mean())*.5),np.log(max(.02,float(stats.x.std())))]+([0.] if free else [])) for a in [-3.,3.]]
        r=fit(stats,k,free,starts=starts,thorough=thorough)
        row,_=measures(stats,r);fits.append(r);rows.append(row)
    table=pd.DataFrame(rows);table['delta_loglik']=table.loglik.max()-table.loglik
    return table,fits

def npmle(stats,k=1,positive=False):
    # Concave log-likelihood in simplex weights. Zero is an explicit sharp-null atom.
    grid=np.array([-.4,-.2,-.1,-.05,-.025,0,.0125,.025,.05,.1,.2,.4,.8])
    if positive:grid=grid[grid>=0]
    x=stats.x.to_numpy()[:,None];s=stats.se.to_numpy()[:,None]
    P=norm.pdf((x-grid)/s)/s; C=norm.cdf((x-grid)/s)
    def obj(w):
        f=np.maximum(P@w,1e-300);F=np.maximum(C@w,1e-300)
        return -np.sum(np.log(k)+np.log(f)+(k-1)*np.log(F))
    def jac(w):
        f=np.maximum(P@w,1e-300);F=np.maximum(C@w,1e-300)
        return -np.sum(P/f[:,None]+(k-1)*C/F[:,None],axis=0)
    initial=np.repeat(1/len(grid),len(grid))
    for it in range(20000):
        updated=initial*(-jac(initial))/(k*len(stats));updated/=updated.sum()
        if np.max(np.abs(updated-initial))<1e-10:break
        initial=updated
    r=minimize(lambda w:obj(w)/len(stats),initial,jac=lambda w:jac(w)/len(stats),method='SLSQP',bounds=[(0,1)]*len(grid),constraints={'type':'eq','fun':lambda w:w.sum()-1,'jac':lambda w:np.ones_like(w)},options={'maxiter':2000,'ftol':1e-12})
    if not r.success or abs(r.x.sum()-1)>1e-6:raise RuntimeError(('NPMLE',r.message))
    weights=np.maximum(r.x,0);weights/=weights.sum();zero=np.where(grid==0)[0][0]
    posterior=P*weights;posterior/=posterior.sum(axis=1,keepdims=True)
    pred=posterior@grid
    return {'K':k,'loglik':-obj(weights),'pi0':weights[zero],'support':grid.tolist(),'weights':weights.tolist()},pred

def stationary_indices(n,rng,length=12):
    starts=rng.integers(0,n,size=n);reset=rng.random(n)<1/length;reset[0]=True
    idx=np.empty(n,int)
    for j in range(n):idx[j]=starts[j] if reset[j] else (idx[j-1]+1)%n
    return idx

def main(boot=0,sim=0,workers=6):
    p=pd.read_csv(DATA,index_col=0);p.index=pd.to_datetime(p.index)
    m=pd.read_csv(META).set_index('Acronym').loc[p.columns]
    years=p.index.year.to_numpy()
    ins=p.copy()
    for name in p:
        ins.loc[(years<int(m.loc[name,'SampleStartYear']))|(years>int(m.loc[name,'SampleEndYear'])),name]=np.nan
    st=statistics(ins);full=statistics(p)
    if len(st)!=212:raise AssertionError(('missing discovery statistics',len(st)))
    st=st.merge(m[['Year','SampleStartYear','SampleEndYear']],left_on='predictor',right_index=True,validate='one_to_one')
    st.to_csv(OUT/'predictor_discovery_statistics.csv',index=False)
    full.to_csv(OUT/'predictor_full_statistics.csv',index=False)
    table,fits=profile(st);table.to_csv(OUT/'table3_fixed_null.csv',index=False)
    free,freefits=profile(st,free=True);free.to_csv(OUT/'tableA1_free_null.csv',index=False)
    best=fits[int(table.loglik.argmax())];row,post=measures(st,best)
    post.to_csv(OUT/'predictor_posteriors.csv',index=False)
    print('BASELINE',row,flush=True)
    print(table.to_string(index=False),flush=True)
    alt,pred=npmle(st);(OUT/'flexible_K1.json').write_text(json.dumps(alt,indent=2))
    # Strict chronological holdout: no fitting return after December 2009.
    cohort=st.loc[(st.Year<=2009)&(st.SampleEndYear<=2009)].copy()
    tf,ff=profile(cohort);trainbest=ff[int(tf.loglik.argmax())]
    trainrow,trainpost=measures(cohort,trainbest)
    nf,npred=npmle(cohort)
    single=ff[0];_,spost=measures(cohort,single)
    vf,vff=profile(cohort,free=True);vbest=vff[int(vf.loglik.argmax())];vrow,vpost=measures(cohort,vbest)
    val=cohort[['predictor','T','x','se','return_sd']].merge(trainpost,on='predictor')
    val['forecast_single']=spost.forecast_SR.to_numpy();val['forecast_flexible']=npred;val['forecast_free']=vpost.forecast_SR.to_numpy()
    later=p.loc[p.index.year>=2010,val.predictor]
    val['holdout_T']=later.count().reindex(val.predictor).to_numpy()
    val['holdout_SR']=later.mean().reindex(val.predictor).to_numpy()/val.return_sd.to_numpy()
    val=val.loc[val.holdout_T>=60].copy()
    val.to_csv(OUT/'chronological_validation.csv',index=False)
    summary={'sample':{'N':len(st),'discovery_T_min':int(st['T'].min()),'discovery_T_mean':float(st['T'].mean()),'discovery_T_max':int(st['T'].max()),'date_start':str(p.index.min().date()),'date_end':str(p.index.max().date()),'mean_se':float(st.se.mean()),'mean_rho':float(st.rho.mean())},'baseline':row,'flexible_single':alt,'validation_train':trainrow,'validation_free_train':vrow,'validation_flexible_train':nf,'validation':{'N':len(val),'mean_observed':float(val.holdout_SR.mean()),'mean_in_sample':float(val.x.mean())}}
    for lab,col in [('Search fixed null','forecast_SR'),('Single fixed null','forecast_single'),('Flexible single trial','forecast_flexible'),('Search free null','forecast_free'),('No shrinkage','x')]:
        summary['validation'][lab]={'mean_forecast':float(val[col].mean()),'MSE':float(np.mean((val[col]-val.holdout_SR)**2)),'mean_error':float(np.mean(val[col]-val.holdout_SR))}
    # Sensitivities change one variance estimator or mean restriction at a time.
    sens=[]
    for method,lag in [('ar1',0),('hac',6),('hac',12),('hac',24),('ar1_min60',0)]:
        ss=statistics(ins,'ar1' if method=='ar1_min60' else method,lag,minobs=60 if method=='ar1_min60' else 36);tb,fs=profile(ss);br=fs[int(tb.loglik.argmax())];r,_=measures(ss,br);r.update(method=method,lag=lag,N=len(ss));sens.append(r)
    pd.DataFrame(sens).to_csv(OUT/'table4_sampling_sensitivity.csv',index=False)
    if boot or sim:
        from fdr_resampling import run as resample
        summary.update(resample(ins,st,fits,later,val,boot,sim,OUT,workers=workers))
    if 'null_calibration' in summary:
        inflation=summary['null_calibration']['pooled_z_sd']
        calibrated=st.copy();calibrated['cutoff_se']=calibrated.se;calibrated['se']*=inflation
        ct,cf=profile(calibrated);cr,_=measures(calibrated,cf[int(ct.loglik.argmax())])
        cr.update(method='ar1_bootstrap_scale',lag=0,N=len(st),null_scale=inflation)
        pd.DataFrame(sens+[cr]).to_csv(OUT/'table4_sampling_sensitivity.csv',index=False)
    from fdr_audits import run as audit
    summary.update(audit(st,full,p,val,table,OUT))
    summary['provenance']={'returns_sha256':hashlib.sha256(DATA.read_bytes()).hexdigest(),'metadata_sha256':hashlib.sha256(META.read_bytes()).hexdigest(),'metadata_url':'https://raw.githubusercontent.com/OpenSourceAP/CrossSection/v2.0.0/SignalDoc.csv','cutoff':'2009-12-31','holdout':'2010-01-01 through 2024-12-31','alpha_positive_tail':.025,'minimum_holdout_months':60}
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False))
    print('SUMMARY',json.dumps(summary,indent=2),flush=True)

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--bootstrap',type=int,default=399);a.add_argument('--simulations',type=int,default=200);args=a.parse_args();main(args.bootstrap,args.simulations)
