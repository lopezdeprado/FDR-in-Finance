"""Joint calendar stationary-block bootstrap and an explicitly simulated K=1 control."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import json
import numpy as np
import pandas as pd
from scipy.optimize import OptimizeResult
from scipy.special import expit
import fdr_model as model

STATE={}

def init(ins,st,fits,later,val):
    STATE.update(ins=ins,st=st,fits=fits,later=later,val=val)

def bootstrap_one(b):
    ins,st,fits,later,val=[STATE[k] for k in ['ins','st','fits','later','val']]
    rng=np.random.default_rng(np.random.SeedSequence(13062026,spawn_key=(b,)))
    ix=model.stationary_indices(len(ins),rng)
    bs=model.statistics(ins.iloc[ix].reset_index(drop=True),minobs=12)
    tb,bf=model.profile(bs,thorough=False,warm=fits)
    tb['replicate']=b;tb['selected']=tb.K==int(tb.loc[tb.loglik.idxmax(),'K'])
    y=later[val.predictor].to_numpy()/val.return_sd.to_numpy()[None,:]
    iy=model.stationary_indices(len(y),rng)
    yy=np.nanmean(y[iy],axis=0)
    vr={'replicate':b,'mean_observed':float(np.mean(yy))}
    for col in ['forecast_SR','forecast_single','forecast_flexible','forecast_free','x']:
        fc=val[col].to_numpy();vr['MSE_'+col]=float(np.mean((fc-yy)**2));vr['error_'+col]=float(np.mean(fc-yy))
    origmeans=st.set_index('predictor').return_mean.reindex(bs.predictor).to_numpy()
    znull=(bs.return_mean.to_numpy()-origmeans)/bs.return_sd.to_numpy()/bs.se.to_numpy()
    return tb.to_dict('records'),vr,dict(zip(bs.predictor,znull))

def simulate_one(b):
    st,fits=STATE['st'],STATE['fits']
    rng=np.random.default_rng(np.random.SeedSequence(20261113,spawn_key=(b,)))
    pi,mu,tau,_=model.params(fits[0].x)
    theta=rng.normal(mu,tau,len(st));theta[rng.random(len(st))<pi]=0
    ss=st.copy();ss['x']=theta+rng.normal(size=len(st))*st.se.to_numpy()
    tb,fs=model.profile(ss,thorough=False,warm=fits)
    r,_=model.measures(ss,fs[int(tb.loglik.argmax())]);r['replicate']=b
    return r

def run(ins,st,fits,later,val,boot=399,sim=200,out=None,workers=6):
    out=Path(out or model.OUT);summary={}
    with ProcessPoolExecutor(max_workers=workers,initializer=init,initargs=(ins,st,fits,later,val)) as pool:
        if boot:
            rows=[];vrows=[];nullrows=[]
            for i,(tb,vr,nr) in enumerate(pool.map(bootstrap_one,range(boot),chunksize=1)):
                rows.extend(tb);vrows.append(vr);nullrows.append(nr)
                if (i+1)%20==0:
                    pd.DataFrame(rows).to_csv(out/'bootstrap_by_K.csv',index=False)
                    print('BOOTSTRAP',i+1,'/',boot,flush=True)
            btab=pd.DataFrame(rows);selected=btab.loc[btab.selected]
            btab.to_csv(out/'bootstrap_by_K.csv',index=False);selected.to_csv(out/'bootstrap_profile.csv',index=False)
            pd.DataFrame(vrows).to_csv(out/'bootstrap_validation.csv',index=False)
            nz=pd.DataFrame(nullrows);nz.to_csv(out/'bootstrap_null_z.csv',index=False)
            sd=nz.std(ddof=1)
            summary['bootstrap']={'replicates':boot,'block_length':12,'family_FDR_interval':selected.family_FDR.quantile([.025,.975]).tolist(),'winner_FDR_interval':selected.winner_FDR.quantile([.025,.975]).tolist(),'K_counts':{str(k):int(v) for k,v in selected.K.value_counts().sort_index().items()},'pi0_interval':selected.pi0.quantile([.025,.975]).tolist()}
            summary['null_calibration']={'pooled_z_sd':float(np.nanstd(nz.to_numpy(),ddof=1)),'median_predictor_z_sd':float(sd.median()),'p95_predictor_z_sd':float(sd.quantile(.95)),'positive_tail_size':float(np.nanmean(nz.to_numpy()>model.ZCRIT))}
            v=pd.DataFrame(vrows)
            summary['validation_bootstrap']={'mean_observed_interval':v.mean_observed.quantile([.025,.975]).tolist(),'MSE_search_minus_single_interval':(v.MSE_forecast_SR-v.MSE_forecast_single).quantile([.025,.975]).tolist(),'MSE_search_minus_flexible_interval':(v.MSE_forecast_SR-v.MSE_forecast_flexible).quantile([.025,.975]).tolist(),'MSE_search_minus_free_interval':(v.MSE_forecast_SR-v.MSE_forecast_free).quantile([.025,.975]).tolist(),'search_bias_interval':v.error_forecast_SR.quantile([.025,.975]).tolist()}
        if sim:
            rows=[]
            for i,r in enumerate(pool.map(simulate_one,range(sim),chunksize=1)):
                rows.append(r)
                if (i+1)%20==0:print('K1 CONTROL',i+1,'/',sim,flush=True)
            pd.DataFrame(rows).to_csv(out/'simulation_K1_control.csv',index=False)
            summary['K1_simulation']={'replicates':sim,'K1_selected_fraction':float(np.mean([r['K']==1 for r in rows])),'median_selected_K':float(np.median([r['K'] for r in rows])),'K_counts':{str(k):int(v) for k,v in pd.Series([r['K'] for r in rows]).value_counts().sort_index().items()}}
    return summary

def resume():
    p=pd.read_csv(model.DATA,index_col=0);p.index=pd.to_datetime(p.index);m=pd.read_csv(model.META).set_index('Acronym').loc[p.columns]
    ins=p.copy()
    for name in p:
        ins.loc[(p.index.year<int(m.loc[name,'SampleStartYear']))|(p.index.year>int(m.loc[name,'SampleEndYear'])),name]=np.nan
    st=pd.read_csv(model.OUT/'predictor_discovery_statistics.csv');tb=pd.read_csv(model.OUT/'table3_fixed_null.csv');fits=[]
    for r in tb.itertuples():
        th=np.array([np.log(r.pi0/(1-r.pi0)),r.delta1,np.log(r.tau1)])
        fit=OptimizeResult(x=th,fun=-r.loglik);fit.k=int(r.K);fit.free=False;fits.append(fit)
    val=pd.read_csv(model.OUT/'chronological_validation.csv');later=p.loc[p.index.year>=2010,val.predictor]
    summary=json.loads((model.OUT/'summary.json').read_text())
    summary.update(run(ins,st,fits,later,val,399,200,model.OUT))
    (model.OUT/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False))
    print(json.dumps({k:summary[k] for k in ['bootstrap','null_calibration','validation_bootstrap','K1_simulation']},indent=2),flush=True)

if __name__=='__main__':resume()
