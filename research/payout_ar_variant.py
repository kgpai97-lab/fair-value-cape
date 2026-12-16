"""
PAYOUT TREATMENT COMPARISON (all mean-targeted, same Step 2, VAR(3)):
  A) 5-var + EXOGENOUS payout  : payout held at latest capped value over the path
  B) 5-var + SEPARATE AR(1)    : payout forecast by a standalone mean-targeted AR(1),
                                 the 5 core vars by the VAR(3); Step 2 uses the AR path
  C) 6-var ENDOGENOUS payout   : payout jointly in the VAR(3) (the final model)

Variant B decouples payout dynamics from the core VAR: payout gets its own
persistence/reversion but cannot interact with (or be informed by) the macro/
valuation variables. Comparing B vs C isolates the VALUE of the cross-dynamics
(does letting payout co-move with rates/inflation/CAPE help, vs its own AR?).
"""

import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

LAGS=3; PAY_AR=1; SHRINK=1.0; CAP=0.5; HORIZON=120
OOS=pd.Timestamp('1960-01-01'); OOS85=pd.Timestamp('1985-01-01')
EVAL_END=pd.Timestamp('2006-12-01'); TRAIN_START=pd.Timestamp('1926-01-01')

df = pd.read_csv('constructed variables - data (3) copy.csv', parse_dates=['date']).sort_values('date')
df['log_payout']=np.log(df['div_payout']).clip(upper=CAP)
c = pd.read_csv('constructed variables - Shiller_clean (1).csv', parse_dates=['date']).set_index('date')
px=c['sp500_price']; div_m=c['dividend']/12.0; mtr=(px+div_m)/px.shift(1)-1.0
def fwd(m,h=HORIZON):
    o=pd.Series(index=m.index,dtype=float); val=m.values
    for i in range(len(val)-h):
        w=val[i+1:i+1+h]
        if not np.isnan(w).any(): o.iloc[i]=np.prod(1+w)**0.1-1
    return o
target_ret=fwd(mtr)

v=pd.DataFrame({'date':df['date']})
v['log_cape_yield']=np.log(df['CAPE_Yield_lag_adjusted']); v['bond_yield']=df['bond yield']
v['yoy_cpi']=df['yoy_cpi_lag2']; v['log_equity_vol']=np.log(df['price vol real'])
v['log_bond_yield_vol']=np.log(df['bond_yield_delta_vol']); v['log_payout']=df['log_payout']
v['cape_raw']=df['CAPE_lag_adjusted']; v=v.set_index('date')
v['real_earn']=c['real_earnings_lag6'].reindex(v.index)
v['exp_infl']=df.set_index('date')['inflation_expectations'].reindex(v.index)
FIVE=['log_cape_yield','bond_yield','yoy_cpi','log_equity_vol','log_bond_yield_vol']
SIX=FIVE+['log_payout']
v=v.dropna(subset=SIX+['cape_raw'])

def fit_t(vals,mu,lags,sh):
    n,k=vals.shape; dev=vals-mu; X=np.empty((n-lags,lags*k))
    for lag in range(lags): X[:,lag*k:(lag+1)*k]=dev[lags-1-lag:n-1-lag]
    return np.linalg.lstsq(X,dev[lags:],rcond=None)[0]*sh
def fc_t(vals,co,mu,steps,lags):
    hist=list(vals[-lags:]); out=[]
    for _ in range(steps):
        lg=np.asarray(hist[-lags:][::-1]); p=mu+(lg-mu).ravel()@co; out.append(p); hist.append(p)
    return np.asarray(out)
def ngrowth(o):
    re=v.loc[:o,'real_earn'].dropna()
    gr=0.02 if len(re)<24 else (re.iloc[-1]/re.iloc[0])**(12/(len(re)-1))-1
    pi=v.loc[:o,'exp_infl'].dropna(); pe=float(pi.iloc[-1]) if len(pi) else 0.02
    return (1+gr)*(1+pe)-1

def run(mode):
    var_cols = SIX if mode=='endogenous' else FIVE
    rows=[]
    for o in v.index[(v.index>=OOS)&(v.index<=EVAL_END)]:
        tr=v.loc[TRAIN_START:o,var_cols].dropna()
        if len(tr)<LAGS+20: continue
        vals=tr.values; mu=vals.mean(axis=0); co=fit_t(vals,mu,LAGS,SHRINK)
        fc=fc_t(vals,co,mu,HORIZON,LAGS); ey=np.exp(fc[:,0]); pe=1/ey

        if mode=='endogenous':
            payout_path=np.exp(fc[:,SIX.index('log_payout')])
        elif mode=='separate_ar':
            # standalone mean-targeted AR(1) on log_payout, forecast 120m
            ps=v.loc[TRAIN_START:o,'log_payout'].dropna().values
            if len(ps)<PAY_AR+20:
                payout_path=np.full(HORIZON, np.exp(ps[-1]) if len(ps) else 0.57)
            else:
                pmu=ps.mean(); pco=fit_t(ps.reshape(-1,1),np.array([pmu]),PAY_AR,SHRINK)
                pf=fc_t(ps.reshape(-1,1),pco,np.array([pmu]),HORIZON,PAY_AR)
                payout_path=np.exp(pf[:,0])
        else:  # exogenous: latest capped payout held constant
            ps=v.loc[:o,'log_payout'].dropna()
            payout_path=np.full(HORIZON, float(np.exp(ps.iloc[-1])) if len(ps) else 0.57)

        cn=v.loc[o,'cape_raw']
        if pd.isna(cn) or cn<=0: continue
        g=ngrowth(o); gm=(1+g)**(1/12)-1
        pf2=np.concatenate([[float(cn)],pe]); mr=np.empty(HORIZON)
        for t in range(HORIZON): mr[t]=(pf2[t+1]-pf2[t])/pf2[t]+gm+ey[t]*payout_path[t]/12
        rows.append({'o':o,'fc':np.prod(1+mr)**0.1-1,'rz':target_ret.get(o,np.nan)})
    r=pd.DataFrame(rows).set_index('o'); r['hist_avg']=np.nan
    for o in r.index:
        cut=o-pd.DateOffset(years=10)
        r.loc[o,'hist_avg']=target_ret[(target_ret.index>=TRAIN_START)&(target_ret.index<=cut)].dropna().mean()
    out={}
    for wl,ws in [('1960',OOS),('1985',OOS85)]:
        s=r[r.index>=ws].dropna(subset=['rz']); e=s['fc']-s['rz']; eb=s['hist_avg']-s['rz']
        out[wl]=dict(rmse=np.sqrt((e**2).mean())*100, bias=e.mean()*100,
                     corr=np.corrcoef(s['rz'],s['fc'])[0,1], bench=np.sqrt((eb**2).mean())*100)
    return out, r

print("="*84)
print("PAYOUT TREATMENT — mean-targeted VAR(3), same Step 2 (real+infl growth)")
print("="*84)
print(f"{'payout treatment':<26}{'window':<8}{'RMSE':>9}{'bias':>9}{'corr':>8}{'bench':>9}{'beats?':>8}")
results={}
for label,mode in [('5-var exogenous','exogenous'),
                   ('5-var + separate AR(1)','separate_ar'),
                   ('6-var endogenous','endogenous')]:
    o,r=run(mode); results[mode]=r
    for wl in ('1960','1985'):
        d=o[wl]; b='yes' if d['rmse']<d['bench'] else 'NO'
        print(f"{label:<26}{wl:<8}{d['rmse']:>8.2f}%{d['bias']:>+8.2f}%{d['corr']:>8.3f}{d['bench']:>8.2f}%{b:>8}")

# DM: does endogenous significantly beat separate-AR? (paired, overlap HAC)
from scipy import stats
def dm(l1,l2,h=HORIZON):
    d=np.asarray(l1)-np.asarray(l2); n=len(d); bw=h-1; e=d-d.mean()
    lrv=(e@e)/n
    for k in range(1,bw+1): lrv+=2*(1-k/(bw+1))*(e[k:]@e[:-k])/n
    if lrv<=0: lrv=(e@e)/n
    dmst=d.mean()/np.sqrt(lrv/n); hln=np.sqrt((n+1-2*h+h*(h-1)/n)/n); dmst*=hln
    return dmst, 2*(1-stats.t.cdf(abs(dmst),df=n-1))
print("\nDM (endogenous vs separate-AR), overlap-corrected, negative => endog better:")
for wl,ws in [('1960',OOS),('1985',OOS85)]:
    re=results['endogenous']; rs=results['separate_ar']
    idx=re.index.intersection(rs.index)
    se=re.loc[idx].dropna(subset=['rz']); ss=rs.loc[idx].dropna(subset=['rz'])
    idx2=se.index.intersection(ss.index)
    le=((se.loc[idx2,'fc']-se.loc[idx2,'rz'])**2)[se.loc[idx2].index>=ws].values
    ls=((ss.loc[idx2,'fc']-ss.loc[idx2,'rz'])**2)[ss.loc[idx2].index>=ws].values
    d,p=dm(le,ls)
    print(f"  {wl}: DM={d:+.2f} p={p:.3f} ({'endog sig better' if d<0 and p<0.05 else 'not sig diff'})")
