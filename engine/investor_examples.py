"""Reproduce Section 7 examples and verify them with complete candidate searches.

The retained Section 4.4 illustration intentionally retains its original 1.96
cutoff, while Section 7 uses the revised one-sided 5% initial cutoff.
"""
from pathlib import Path
import json
import numpy as np
from scipy.stats import norm
from recalculate_one_sided import sfdr_examples

HERE=Path(__file__).resolve().parents[1]


def simulate(k, target, shared, rho=0., trials=200000, seed=20261115):
    rng=np.random.default_rng(seed)
    counts=np.zeros(3,dtype=np.int64)
    for lo in range(0,trials,10000):
        n=min(10000,trials-lo)
        if shared:
            genuine=np.broadcast_to(rng.random((n,1))>=.9,(n,k))
        else:
            genuine=rng.random((n,k))>=.9
        errors=(np.sqrt(rho)*rng.normal(size=(n,1))
                + np.sqrt(1-rho)*rng.normal(size=(n,k)))
        scores=2*genuine+errors
        winner=np.argmax(scores,axis=1)
        approved=scores[np.arange(n),winner]>=norm.isf(.05)
        counts+=np.array([approved.sum(),
                          (approved&~genuine[np.arange(n),winner]).sum(),
                          (approved&~genuine.any(axis=1)).sum()])
    estimate=counts[1]/counts[0]
    se=np.sqrt(target*(1-target)/counts[0])
    if abs(estimate-target)>6*se+1e-6:
        raise AssertionError(('Candidate-search simulation discrepancy',k,shared,rho,estimate,target,se))
    return dict(K=k,shared_status=shared,rho=rho,trials=trials,
                approvals=int(counts[0]),selected_FDR=float(estimate),
                family_FDR=float(counts[2]/counts[0]),
                exact_selected_FDR=float(target),Monte_Carlo_SE=float(se))


def retained_illustration():
    pi=.95;delta=.3;k=10;c=1.96
    alpha=norm.sf(c);beta=norm.cdf(c-delta)
    g=pi*norm.cdf(c)+(1-pi)*norm.cdf(c-delta)
    family_prior=pi**k
    family_alpha=-np.expm1(k*norm.logcdf(c))
    family_beta=(g**k-(pi*norm.cdf(c))**k)/(1-family_prior)
    family_fdr=family_prior*family_alpha/(1-g**k)
    pib=.15
    fdrb=pib*alpha/(pib*alpha+(1-pib)*(1-beta))
    assert abs(family_fdr-.575)<.001
    return dict(cutoff=c,case_A=dict(K=k,pi0=pi,delta=delta,alpha=float(alpha),
                beta=float(beta),family_null_prevalence=family_prior,
                family_alpha=float(family_alpha),family_beta=float(family_beta),
                family_FDR=float(family_fdr)),
                case_B=dict(K=1,pi0=pib,alpha=float(alpha),beta=float(beta),FDR=float(fdrb)))


def main():
    exact=sfdr_examples()
    simulations=[]
    for row in exact['table5']:
        for shared,key in ((True,'shared_FDR'),(False,'iid_FDR')):
            simulations.append(simulate(row['K'],row[key],shared,seed=20261115+row['K']*3+int(shared)))
    for i,row in enumerate(exact['table6']):
        if row['rho'] in (0,1):continue
        simulations.append(simulate(10,row['FDR'],True,rho=row['rho'],seed=20261190+i))
    result=dict(section_4_4=retained_illustration(),section_7=exact,
                candidate_search_simulations=simulations,
                simulation_tolerance='6 Monte Carlo standard errors')
    (HERE/'results/investor_verification.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
