"""Recalculate positive-Sharpe discovery errors from the archived fitted models.

The likelihood and fitted atom/slab effects are unchanged.  The primary null is
theta <= 0 and the discovery cutoff is norm.ppf(.95) times the original standard
error.  Point-null calculations are retained only as explicitly labelled checks.
"""
from pathlib import Path
from types import SimpleNamespace
import argparse, ast, json, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import norm
from scipy.integrate import quad
from scipy.optimize import brentq
from numpy.polynomial.legendre import leggauss

ROOT = Path(__file__).resolve().parent / 'archive_inputs'
sys.path.insert(0, str(ROOT))
import fdr_model as base
import fdr_selected as selected

OUT = Path(__file__).resolve().parents[1] / 'results'
OUT.mkdir(exist_ok=True)
ALPHA = .05
ZCRIT = float(norm.isf(ALPHA))


def measures(st, row, zcrit=ZCRIT, nodes=192):
    """Equal-study pooled FDR, with both directional and sharp-null audit targets."""
    th = np.asarray(row['parameters'], float)
    model = row.get('model', 'iid_normal')
    kind, alt = model.split('_')
    fixed_k = row.get('K') if kind == 'fixed' else None
    if fixed_k is not None:
        kind = 'iid'
    atom, mu, tau = expit(th[0]), th[1], np.exp(th[2])
    scale = float(row.get('null_scale', 1.))
    s = st.se.to_numpy() * scale
    c = zcrit * st.se.to_numpy()
    pn = float(norm.cdf(-mu/tau)) if alt == 'normal' else 0.
    directional_pi = float(atom + (1-atom)*pn)
    u, v = leggauss(nodes)
    start = c / s
    zz = start[:, None] + (u+1)*(12-start[:, None])/2
    ww = v*(12-start[:, None])/2
    xx = zz*s[:, None]
    if fixed_k is None:
        lcdf, _, ln0, ln1 = selected.distribution(th, xx, s[:, None], kind, alt)
        lFc = selected.distribution(th, c, s, kind, alt)[0]
        atom_density, slab_density = np.exp(ln0), np.exp(ln1)
    else:
        lg, _, _, la0, _, ld0, la1, _, ld1 = selected.primitive(th, xx, s[:, None], alt)
        lhprime = np.log(fixed_k)+(fixed_k-1)*lg
        atom_density = np.exp(np.log(atom)+ld0+lhprime)
        slab_density = np.exp(np.log1p(-atom)+ld1+lhprime)
        lFc = fixed_k*selected.primitive(th, c, s, alt)[0]
    if alt == 'normal':
        omega = np.hypot(s, tau)
        post_m = mu + tau*tau/(s[:, None]**2+tau*tau)*(xx-mu)
        post_s = s[:, None]*tau/omega[:, None]
        negative_posterior = norm.cdf(-post_m/post_s)
        slab_primitive_density = norm.pdf((xx-mu)/omega[:, None])/omega[:, None]
        neg_primitive_tail = np.sum(ww*s[:, None]*slab_primitive_density*negative_posterior, axis=1)
    else:
        negative_posterior = np.zeros_like(xx)
        neg_primitive_tail = np.zeros(len(s))
    neg_primitive_cdf = np.maximum(pn-neg_primitive_tail, 0.)
    c0 = norm.cdf(c/s)
    a0 = atom*c0+(1-atom)*neg_primitive_cdf
    disc = -np.expm1(lFc)
    w_atom = np.sum(ww*s[:, None]*atom_density, axis=1)
    w_negative = np.sum(ww*s[:, None]*slab_density*negative_posterior, axis=1)
    if fixed_k is not None:
        fam = directional_pi**fixed_k - a0**fixed_k
        fam_atom = atom**fixed_k*(1-c0**fixed_k)
        family_prior = directional_pi**fixed_k
    elif kind == 'iid':
        p = expit(th[3])
        H = lambda x: p*x/(1-(1-p)*x)
        fam = H(directional_pi)-H(a0)
        fam_atom = H(atom)-H(atom*c0)
        family_prior = H(directional_pi)
    else:
        # With probability atom every candidate has theta=0. Otherwise exactly
        # one has a continuous effect, which may be nonpositive in the Gaussian
        # model.  This event must also enter the directional family numerator.
        p = expit(th[3]); D = 1-(1-p)*c0
        fam = directional_pi-p*(atom*c0+(1-atom)*neg_primitive_cdf)/D
        fam_atom = atom*(1-p*c0/D)
        family_prior = directional_pi
    denominator = np.sum(disc)
    result = dict(row)
    result.update(alpha=ALPHA, zcrit=float(zcrit),
                  atom_weight=float(atom), null_prevalence=directional_pi,
                  family_null_prevalence=float(family_prior),
                  family_FDR=float(np.sum(fam)/denominator),
                  selected_FDR=float(np.sum(w_atom+w_negative)/denominator),
                  point_family_FDR=float(np.sum(fam_atom)/denominator),
                  point_selected_FDR=float(np.sum(w_atom)/denominator),
                  discovery_probability=float(np.mean(disc)))
    if not (-1e-12 <= result['family_FDR'] <= result['selected_FDR']+1e-10 <= 1+1e-10):
        raise AssertionError(('Directional event containment', result))
    if result['point_selected_FDR'] > result['selected_FDR']+1e-10:
        raise AssertionError('Point null is not a subset of directional null')
    return result


def posterior(st, row):
    th = np.asarray(row['parameters'], float); scale=float(row.get('null_scale',1.))
    s=st.se.to_numpy()*scale; x=st.x.to_numpy()
    kind,alt=row['model'].split('_')
    _,lf,l0,l1=selected.distribution(th,x,s,kind,alt)
    atom_post=np.exp(l0-lf)
    mu=th[1];tau=np.exp(th[2])
    if alt=='normal':
        m=mu+tau*tau/(s*s+tau*tau)*(x-mu)
        v=s*tau/np.hypot(s,tau)
        null=atom_post+(1-atom_post)*norm.cdf(-m/v)
        forecast=(1-atom_post)*m
    else:
        null=atom_post
        z=(x-s*s/tau-mu)/s
        m=x-s*s/tau+s*np.exp(norm.logpdf(z)-norm.logcdf(z))
        forecast=(1-atom_post)*m
    return pd.DataFrame({'predictor':st.predictor, 'posterior_zero_atom':atom_post,
                         'posterior_nonpositive':null, 'forecast_SR':forecast})


def initial():
    st=pd.read_csv(ROOT/'results/predictor_discovery_statistics.csv')
    old=json.loads((ROOT/'results/selected_summary.json').read_text())
    rows=[]
    for r in old['models']:
        legacy=measures(st,r,zcrit=norm.isf(.025))
        assert abs(legacy['point_selected_FDR']-r['winner_FDR'])<2e-10
        assert abs(legacy['selected_FDR']-r['directional_winner_FDR'])<2e-10
        assert abs(legacy['point_family_FDR']-r['family_FDR'])<2e-10
        new=measures(st,r);rows.append(new)
        print(new['model'],json.dumps({k:new[k] for k in ['null_prevalence','family_FDR','selected_FDR','point_selected_FDR','discovery_probability']}),flush=True)
    fixed=[]
    for _,r in pd.read_csv(ROOT/'results/table3_fixed_null.csv').iterrows():
        if int(r.K) not in (1,6):continue
        row={'model':'fixed_normal','K':int(r.K),'parameters':[np.log(r.pi0/(1-r.pi0)),r.delta1,np.log(r.tau1)],'null_scale':1.,'loglik':float(r.loglik),'mean_K':int(r.K)}
        legacy=measures(st,row,zcrit=norm.isf(.025))
        assert abs(legacy['point_selected_FDR']-r.winner_FDR)<2e-9
        new=measures(st,row);fixed.append(new)
        print('FIXED',r.K,json.dumps({k:new[k] for k in ['null_prevalence','family_FDR','selected_FDR']}),flush=True)
    out={'alpha':ALPHA,'zcrit':ZCRIT,'models':rows,'fixed':fixed,'legacy_results_reproduced':True}
    (OUT/'initial.json').write_text(json.dumps(out,indent=2))
    return out


def calendar_worker(args):
    i,row=args
    panel=pd.read_csv(ROOT/'PredictorLSretWide.csv',index_col=0)
    panel.index=pd.to_datetime(panel.index)
    meta=pd.read_csv(ROOT/'SignalDoc.csv').set_index('Acronym')
    for name in panel:
        panel.loc[(panel.index.year<int(meta.loc[name,'SampleStartYear']))|
                  (panel.index.year>int(meta.loc[name,'SampleEndYear'])),name]=np.nan
    rng=np.random.default_rng(np.random.SeedSequence(13062026,spawn_key=(int(i),)))
    ix=base.stationary_indices(len(panel),rng)
    st=base.statistics(panel.iloc[ix].reset_index(drop=True),minobs=12)
    legacy=measures(st,row,zcrit=norm.isf(.025),nodes=96)
    if abs(legacy['point_selected_FDR']-row['winner_FDR'])>2e-8:
        raise AssertionError(('Calendar reconstruction mismatch',i,legacy['point_selected_FDR'],row['winner_FDR']))
    return measures(st,row,nodes=128)


def archive_audit(st,row,studies=200000):
    th=np.asarray(row['parameters']);atom=expit(th[0]);mu=th[1];tau=np.exp(th[2]);p=expit(th[3])
    rng=np.random.default_rng(20261118);counts=np.zeros(3,dtype=np.int64)
    for lo in range(0,studies,1000):
        n=min(1000,studies-lo);s=rng.choice(st.se.to_numpy(),n)
        k=rng.geometric(p,n);starts=np.r_[0,np.cumsum(k)[:-1]];idx=np.repeat(np.arange(n),k)
        atom_status=rng.random(len(idx))<atom
        theta=rng.normal(mu,tau,len(idx));theta[atom_status]=0.
        score=theta+s[idx]*rng.normal(size=len(idx));winner=np.maximum.reduceat(score,starts)
        win_null=np.logical_or.reduceat((theta<=0)&(score==winner[idx]),starts)
        fam_null=np.logical_and.reduceat(theta<=0,starts)
        approved=winner>=ZCRIT*s
        counts+=np.array([approved.sum(),(approved&win_null).sum(),(approved&fam_null).sum()])
    target=np.array([row['selected_FDR'],row['family_FDR']]);estimate=counts[1:]/counts[0]
    se=np.sqrt(estimate*(1-estimate)/counts[0])
    assert np.all(np.abs(estimate-target)<6*se+1e-6)
    return dict(studies=studies,discoveries=int(counts[0]),selected_FDR=float(estimate[0]),
                family_FDR=float(estimate[1]),Monte_Carlo_SE=se.tolist(),exact=target.tolist())


def sfdr_examples():
    pi=.9;delta=2.;q=.1
    def shared(c,k):
        a0=-np.expm1(k*norm.logcdf(c));a1=-np.expm1(k*norm.logcdf(c-delta))
        return float(pi*a0/(pi*a0+(1-pi)*a1))
    def iid(c,k):
        fun=lambda x:k*pi*norm.pdf(x)*(pi*norm.cdf(x)+(1-pi)*norm.cdf(x-delta))**(k-1)
        den=-np.expm1(k*np.log(pi*norm.cdf(c)+(1-pi)*norm.cdf(c-delta)))
        return quad(fun,c,np.inf,epsabs=2e-12)[0]/den
    def correlated(c,rho,k=10):
        if rho==1:return shared(c,1)
        if rho==0:return shared(c,k)
        def tail(mu):
            fun=lambda u:norm.pdf(u)*(-np.expm1(k*norm.logcdf((c-mu-np.sqrt(rho)*u)/np.sqrt(1-rho))))
            return quad(fun,-np.inf,np.inf,epsabs=2e-12,limit=250)[0]
        a0,a1=tail(0.),tail(delta)
        return pi*a0/(pi*a0+(1-pi)*a1)
    t5=[]
    for k in [1,5,10,20]:
        sh=brentq(lambda c:shared(c,k)-q,2,5,xtol=1e-13)
        it=brentq(lambda c:iid(c,k)-q,2,5,xtol=1e-13)
        t5.append({'K':k,'shared_FDR':shared(ZCRIT,k),'shared_cutoff':sh,
                   'iid_FDR':iid(ZCRIT,k),'iid_cutoff':it})
    t6=[]
    for rho in [0.,.5,.9,1.]:
        t6.append({'rho':rho,'FDR':correlated(ZCRIT,rho),
                   'cutoff':brentq(lambda c:correlated(c,rho)-q,2,5,xtol=1e-13)})
    k=10;c=3.2
    exact=pi*norm.pdf(c)*norm.cdf(c)**(k-1)
    exact/=exact+(1-pi)*norm.pdf(c-delta)*norm.cdf(c-delta)**(k-1)
    updated=exact*norm.pdf(2.)/(exact*norm.pdf(2.)+(1-exact)*norm.pdf(0.))
    iid_exact=pi*norm.pdf(c)/(pi*norm.pdf(c)+(1-pi)*norm.pdf(c-delta))
    den=-np.expm1(k*np.log(pi*norm.cdf(ZCRIT)+(1-pi)*norm.cdf(ZCRIT-delta)))
    family=pi**k*(-np.expm1(k*norm.logcdf(ZCRIT)))/den
    result={'alpha':ALPHA,'c':ZCRIT,'table5':t5,'table6':t6,
            'iid_K10_family_FDR_at_initial_cutoff':family,
            'table7':{'threshold_event':shared(c,k),'exact_score':exact,'with_validation':updated,'iid_exact':iid_exact},
            'uncertain_budget_range_at_3point2':[shared(3.2,1),shared(3.2,20)]}
    (OUT/'sfdr_examples.json').write_text(json.dumps(result,indent=2))
    return result


def full(workers=4,resume=False):
    first=initial();st=pd.read_csv(ROOT/'results/predictor_discovery_statistics.csv')
    old=json.loads((ROOT/'results/selected_summary.json').read_text())
    panel=pd.read_csv(ROOT/'PredictorLSretWide.csv',index_col=0);panel.index=pd.to_datetime(panel.index)
    meta=pd.read_csv(ROOT/'SignalDoc.csv').set_index('Acronym')
    ins=panel.copy()
    for name in panel:
        ins.loc[(panel.index.year<int(meta.loc[name,'SampleStartYear']))|
                (panel.index.year>int(meta.loc[name,'SampleEndYear'])),name]=np.nan
    # Check the exact discovery samples against the archived sufficient statistics.
    fresh=base.statistics(ins)
    assert np.max(abs(fresh.x.to_numpy()-st.x.to_numpy()))<2e-14
    assert np.max(abs(fresh.se.to_numpy()-st.se.to_numpy()))<2e-14
    sensitivity=[]
    for row in old['sampling_sensitivity']:
        method=row['method']
        ss=base.statistics(ins,'hac',int(method.split()[-1])) if method.startswith('HAC') else st
        legacy=measures(ss,row,zcrit=norm.isf(.025))
        assert abs(legacy['point_selected_FDR']-row['winner_FDR'])<2e-10
        new=measures(ss,row);sensitivity.append(new)
    pd.DataFrame(sensitivity).to_csv(OUT/'sampling_sensitivity.csv',index=False)
    primary=first['models'][0]
    cohort=st.loc[(st.Year<=2009)&(st.SampleEndYear<=2009)].copy()
    train_post=posterior(cohort,old['training'])
    val=pd.read_csv(ROOT/'results/selected_chronological_validation.csv')
    val=val.merge(train_post[['predictor','posterior_nonpositive','forecast_SR']],on='predictor',suffixes=('_old',''),validate='one_to_one')
    assert np.max(abs(val.forecast_SR-val.forecast_SR_old))<2e-12
    keep=(val.posterior_nonpositive<val.posterior_nonpositive.quantile(.75)).to_numpy()
    oldkeep=(val.posterior_null_winner<val.posterior_null_winner.quantile(.75)).to_numpy()
    y=panel.loc[panel.index.year>=2010,val.predictor].to_numpy()/val.return_sd.to_numpy()[None,:]
    portfolios=np.column_stack([np.nanmean(y,axis=1),np.nanmean(y[:,keep],axis=1),np.nanmean(y[:,~keep],axis=1)])
    rng=np.random.default_rng(931641);gains=[]
    for i in range(399):
        ix=base.stationary_indices(len(y),rng);ports=portfolios[ix]
        gains.append(np.sqrt(12)*(ports[:,1].mean()/ports[:,1].std(ddof=1)-ports[:,0].mean()/ports[:,0].std(ddof=1)))
    portfolio={'retained_N':int(keep.sum()),'excluded_N':int((~keep).sum()),'changed_memberships':int(np.sum(keep!=oldkeep)),
               'mean_returns':portfolios.mean(axis=0).tolist(),
               'annualized_SRs':(np.sqrt(12)*portfolios.mean(axis=0)/portfolios.std(axis=0,ddof=1)).tolist(),
               'SR_gain_interval':np.quantile(gains,[.025,.975]).tolist()}
    val.to_csv(OUT/'chronological_validation.csv',index=False)
    print('PORTFOLIO',json.dumps(portfolio),flush=True)
    # Re-use the fitted bootstrap parameters: no threshold appears in the likelihood.
    if resume and (OUT/'parametric_bootstrap.csv').exists():
        bt=pd.read_csv(OUT/'parametric_bootstrap.csv')
        assert len(bt)==399 and np.allclose(bt.zcrit,ZCRIT)
    else:
        boot=[]
        for _,r in pd.read_csv(ROOT/'results/selected_parametric_bootstrap.csv').iterrows():
            row=r.to_dict();row['parameters']=ast.literal_eval(row['parameters'])
            boot.append(measures(st,row,nodes=128))
        bt=pd.DataFrame(boot);bt.to_csv(OUT/'parametric_bootstrap.csv',index=False)
    print('PARAMETRIC BOOTSTRAP',bt.selected_FDR.quantile([.025,.975]).tolist(),flush=True)
    jobs=[]
    for _,r in pd.read_csv(ROOT/'results/selected_bootstrap.csv').iterrows():
        row=r.to_dict();row['parameters']=ast.literal_eval(row['parameters'])
        jobs.append((int(row['replicate']),row))
    if resume and (OUT/'calendar_stability.csv').exists():
        ct=pd.read_csv(OUT/'calendar_stability.csv')
        assert len(ct)==399 and np.allclose(ct.zcrit,ZCRIT)
    else:
        calendar=[]
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for i,result in enumerate(pool.map(calendar_worker,jobs,chunksize=1)):
                calendar.append(result)
                if (i+1)%50==0:print('CALENDAR AUDIT',i+1,flush=True)
        ct=pd.DataFrame(calendar);ct.to_csv(OUT/'calendar_stability.csv',index=False)
    audited=archive_audit(st,primary)
    doubled=measures(st,primary,nodes=384)
    qerr=abs(primary['selected_FDR']-doubled['selected_FDR'])
    ferr=abs(primary['family_FDR']-doubled['family_FDR'])
    assert max(qerr,ferr)<1e-10
    theta_cdf_checks=[]
    th=np.array(primary['parameters']);mu=th[1];tau=np.exp(th[2]);pi=expit(th[0])
    # Independent integration over the latent true effect checks the CDF grouping.
    for s in np.quantile(st.se,[0,.5,1.]):
        c=ZCRIT*s;w=np.hypot(s,tau)
        via_effect=quad(lambda t:norm.pdf(t,mu,tau)*norm.sf((c-t)/s),-np.inf,0,epsabs=2e-13)[0]
        via_score=quad(lambda x:norm.pdf(x,mu,w)*norm.cdf(-(mu+tau*tau/(s*s+tau*tau)*(x-mu))/(s*tau/w)),c,np.inf,epsabs=2e-13)[0]
        theta_cdf_checks.append(abs(via_effect-via_score))
    assert max(theta_cdf_checks)<1e-10
    ztable=pd.read_csv(ROOT/'results/bootstrap_null_z.csv')
    zvals=ztable.to_numpy(float).ravel()
    zvals=zvals[np.isfinite(zvals)]
    null_tail=float(np.mean(zvals>=ZCRIT))
    result=dict(first,sampling_sensitivity=sensitivity,portfolio_validation=portfolio,
                bootstrap={'replications':len(bt),'selected_FDR_interval':bt.selected_FDR.quantile([.025,.975]).tolist(),'family_FDR_interval':bt.family_FDR.quantile([.025,.975]).tolist()},
                calendar={'replications':len(ct),'selected_FDR_interval':ct.selected_FDR.quantile([.025,.975]).tolist(),'family_FDR_interval':ct.family_FDR.quantile([.025,.975]).tolist()},
                null_bootstrap_tail_at_1point645=null_tail,
                verification={'archive_simulation':audited,'quadrature_selected_error':qerr,'quadrature_family_error':ferr,'independent_theta_integration_errors':theta_cdf_checks,
                              'discovery_statistics_reproduced':True,'forecasts_unchanged':True},sfdr=sfdr_examples())
    (OUT/'one_sided_summary.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    print('DONE',json.dumps({k:result[k] for k in ['bootstrap','calendar','null_bootstrap_tail_at_1point645','verification']}),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--full',action='store_true')
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--resume',action='store_true')
    args=parser.parse_args()
    full(args.workers,args.resume) if args.full else initial()
