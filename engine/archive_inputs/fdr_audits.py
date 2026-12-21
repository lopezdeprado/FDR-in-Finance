"""Independent probability, units, chronology, portfolio, and earlier-specification audits."""
from pathlib import Path
import hashlib
import numpy as np
import pandas as pd
from scipy.special import log_ndtr
from scipy.stats import norm
from numpy.polynomial.legendre import leggauss
import fdr_model as model

def run(st,full,p,val,table,out,replications=399):
    out=Path(out);answer={};errors=[]
    for r in table.itertuples():
        pi,mu,tau,k=r.pi0,r.delta1,r.tau1,r.K;s=st.se.to_numpy();z=st.x.to_numpy()/s;sig=np.sqrt(1+(tau/s)**2)
        lh=np.logaddexp(np.log(pi)+log_ndtr(z),np.log1p(-pi)+log_ndtr((z-mu/s)/sig))
        lf=np.logaddexp(np.log(pi)+norm.logpdf(z),np.log1p(-pi)+norm.logpdf((z-mu/s)/sig)-np.log(sig))
        ll=np.sum(np.log(k)+(k-1)*lh+lf);errors.append(abs(ll-(r.loglik+np.log(s).sum())))
    if max(errors)>1e-9:raise AssertionError(('Units invariance',max(errors)))
    if not np.all(table.winner_FDR+1e-10>=table.family_FDR):raise AssertionError('FDR event containment')
    if abs(table.iloc[0].winner_FDR-table.iloc[0].family_FDR)>1e-10:raise AssertionError('K=1 equality')
    if not ((st.Year>=st.SampleEndYear).all()):
        # Some papers use an original sample extending into publication year; later years would invalidate the cohort.
        bad=st.loc[st.Year<st.SampleEndYear,['predictor','Year','SampleEndYear']]
        raise AssertionError(('Publication/sample chronology',bad.to_dict('records')))
    cohort=st.set_index('predictor').loc[val.predictor]
    if not ((cohort.Year<=2009)&(cohort.SampleEndYear<=2009)).all():
        raise AssertionError('Training sample enters the holdout')
    expected_returns_hash='79aa0896d79924e1efa83f9afe51a3b4ce94137adfd2c5c3fd2d5d350532ee18'
    if hashlib.sha256(model.DATA.read_bytes()).hexdigest()!=expected_returns_hash:
        raise AssertionError('Return panel differs from the archived supplied input')
    answer['pivotalization_max_error']=max(errors)
    # Directional H0: theta <= 0, using the same fitted Gaussian effect model.
    # A negative genuine effect is non-null for a point test, but false for a positive-return claim.
    sn=st.se.to_numpy()[:,None];nodes,weights=leggauss(160)
    z=(nodes+1)*(14-model.ZCRIT)/2+model.ZCRIT;zw=weights*(14-model.ZCRIT)/2
    direction=[]
    for r in table.itertuples():
        pi,mu,tau,k=r.pi0,r.delta1,r.tau1,r.K;omega=np.sqrt(sn*sn+tau*tau);x=sn*z
        H=pi*norm.cdf(z)+(1-pi)*norm.cdf((x-mu)/omega)
        postmean=mu+tau*tau/(sn*sn+tau*tau)*(x-mu);postsd=sn*tau/omega
        density=pi*norm.pdf(z)+(1-pi)*sn/omega*norm.pdf((x-mu)/omega)*norm.cdf(-postmean/postsd)
        c=model.ZCRIT*sn[:,0];den=np.mean(1-(pi*norm.cdf(model.ZCRIT)+(1-pi)*norm.cdf((c-mu)/omega[:,0]))**k)
        win=k*np.mean(np.sum(zw*density*H**(k-1),axis=1))/den
        a=-mu/tau
        if a<=-12:
            joint=pi*norm.cdf(c/sn[:,0])
        else:
            u=(nodes+1)*(a+12)/2-12;uw=weights*(a+12)/2
            joint=pi*norm.cdf(c/sn[:,0])+(1-pi)*np.sum(uw*norm.pdf(u)*norm.cdf((c[:,None]-mu-tau*u)/sn),axis=1)
        prior=pi+(1-pi)*norm.cdf(a);fam=np.mean(prior**k-joint**k)/den
        if win+1e-9<r.winner_FDR or fam+1e-9<r.family_FDR:raise AssertionError('Directional event containment')
        direction.append({'K':k,'directional_family_FDR':fam,'directional_selected_FDR':win})
    pd.DataFrame(direction).to_csv(out/'directional_FDR.csv',index=False)
    bestindex=int(table.loglik.argmax());answer['directional_baseline']=direction[bestindex]
    # The fixed 75% retention rule is calculated from training posterior null probabilities only.
    keep=val.posterior_null_winner.to_numpy()<val.posterior_null_winner.quantile(.75)
    later=p.loc[p.index.year>=2010,val.predictor]
    y=later.to_numpy()/val.return_sd.to_numpy()[None,:]
    allret=np.nanmean(y,axis=1);kept=np.nanmean(y[:,keep],axis=1);excluded=np.nanmean(y[:,~keep],axis=1)
    pd.DataFrame({'date':later.index,'all':allret,'retained':kept,'excluded':excluded}).to_csv(out/'portfolio_validation.csv',index=False)
    rng=np.random.default_rng(931641);draws=[]
    for b in range(replications):
        ix=model.stationary_indices(len(y),rng);aa=allret[ix];kk=kept[ix];ee=excluded[ix]
        draws.append([kk.mean()-aa.mean(),kk.mean()-ee.mean(),np.sqrt(12)*(kk.mean()/kk.std(ddof=1)-aa.mean()/aa.std(ddof=1))])
    draws=np.array(draws)
    answer['portfolio_validation']={'retained_N':int(keep.sum()),'excluded_N':int((~keep).sum()),'mean_all':float(allret.mean()),'mean_retained':float(kept.mean()),'mean_excluded':float(excluded.mean()),'annualized_SR_all':float(np.sqrt(12)*allret.mean()/allret.std(ddof=1)),'annualized_SR_retained':float(np.sqrt(12)*kept.mean()/kept.std(ddof=1)),'annualized_SR_excluded':float(np.sqrt(12)*excluded.mean()/excluded.std(ddof=1)),'mean_gain_interval':np.quantile(draws[:,0],[.025,.975]).tolist(),'retained_minus_excluded_interval':np.quantile(draws[:,1],[.025,.975]).tolist(),'SR_gain_interval':np.quantile(draws[:,2],[.025,.975]).tolist()}
    # Earlier pooled specifications are diagnostics, not baseline models.
    rows=[]
    for mode,floor in [('raw',.1),('raw',0.),('pivotal',2.)]:
        ss=full.copy()
        if mode=='pivotal':ss['x']=ss.x/ss.se
        ss['se']=1.
        starts=[np.array([np.log(.973/.027),.316,np.log(.062),np.log(.105)])] if mode=='raw' and floor else None
        fit=model.fit(ss,5,free=True,thorough=True,starts=starts,mean_floor=floor)
        pi,mu,tau,s0=model.params(fit.x,True);s1=np.sqrt(s0*s0+tau*tau);K=5
        c=norm.ppf(.975)*full.se.to_numpy() if mode=='raw' else np.full(len(full),norm.ppf(.975))
        F0=norm.cdf(c/s0);F1=norm.cdf((c-mu)/s1);den=np.mean(1-(pi*F0+(1-pi)*F1)**K)
        family=pi**K*np.mean(1-F0**K)/den
        n,w=leggauss(128);start=c/s0;z=start[:,None]+(n[None,:]+1)*(12-start[:,None])/2;weights=w[None,:]*(12-start[:,None])/2
        H=pi*norm.cdf(z)+(1-pi)*norm.cdf((z*s0-mu)/s1)
        winner=K*pi*np.mean(np.sum(weights*norm.pdf(z)*H**(K-1),axis=1))/den
        rows.append({'mode':mode,'mean_floor':floor,'K':5,'pi0':pi,'delta1':mu,'sigma0':s0,'sigma1':s1,'loglik':-fit.fun,'family_FDR':family,'winner_FDR':winner})
    pd.DataFrame(rows).to_csv(out/'legacy_pooled_audit.csv',index=False)
    answer['legacy_audit']=rows
    # Section 5 is an illustrative sensitivity exercise, not an empirical calibration.
    sensitivity=[]
    for alpha in [.025,.05]:
        for power in [.05,.10,.20,.50]:
            for pi in [.50,.56,.75,.90,.95]:
                for k in range(1,11):
                    q=pi*(1-alpha)+(1-pi)*(1-power)
                    discovery=1-q**k
                    family=pi**k*(1-(1-alpha)**k)/discovery
                    sensitivity.append({'alpha_positive_tail':alpha,'power':power,'pi0':pi,'K':k,'family_FDR':family})
    pd.DataFrame(sensitivity).to_csv(out/'illustrative_sensitivity.csv',index=False)
    answer['verification']={'point_null_positive_tail':.025,'FDR_event_containment':True,'K1_target_equality':True,'studentization_invariance':True,'source_returns_unchanged':True,'chronological_holdout_start':'2010-01-01','holdout_portfolio_bootstrap_replications':replications}
    return answer

