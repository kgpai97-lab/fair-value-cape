"""
VAR(12) with the SAME specs as the final model (mean-targeted 6-var, real+expected-
inflation growth, endogenous capped payout) — direct comparison to VAR(3).
Reports RMSE/bias/benchmark AND the 40-yr reversion gate at 3 origins, since the
Davis et al. (2018) reference VAR(12).
"""

import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

SHRINK=1.0; CAP=0.5; HORIZON=120; SANITY=480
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
SIX=['log_cape_yield','bond_yield','yoy_cpi','log_equity_vol','log_bond_yield_vol','log_payout']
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

def run(lags):
    rows=[]
    for o in v.index[(v.index>=OOS)&(v.index<=EVAL_END)]:
        tr=v.loc[TRAIN_START:o,SIX].dropna()
        if len(tr)<lags+20: continue
        vals=tr.values; mu=vals.mean(axis=0); co=fit_t(vals,mu,lags,SHRINK)
        fc=fc_t(vals,co,mu,HORIZON,lags); ey=np.exp(fc[:,0]); pe=1/ey
        pp=np.exp(fc[:,SIX.index('log_payout')]); cn=v.loc[o,'cape_raw']
        if pd.isna(cn) or cn<=0: continue
        g=ngrowth(o); gm=(1+g)**(1/12)-1
        pf=np.concatenate([[float(cn)],pe]); mr=np.empty(HORIZON)
        for t in range(HORIZON): mr[t]=(pf[t+1]-pf[t])/pf[t]+gm+ey[t]*pp[t]/12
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
    return out
def revgate(lags):
    res={}
    for origin in [pd.Timestamp('1970-01-01'),pd.Timestamp('1985-01-01'),pd.Timestamp('1995-01-01')]:
        tr=v.loc[TRAIN_START:origin,SIX].dropna(); vals=tr.values; mu=vals.mean(axis=0)
        co=fit_t(vals,mu,lags,SHRINK); fc=fc_t(vals,co,mu,SANITY,lags)
        res[origin.year]=np.max(np.abs(fc[-1]-mu))
    return res

print("="*80)
print("SAME SPECS, VAR(3) vs VAR(12) — mean-targeted 6-var, real+infl growth")
print("="*80)
print(f"{'lag':<5}{'window':<8}{'RMSE':>9}{'bias':>9}{'corr':>8}{'bench':>9}{'beats?':>8}")
for lags in [3,12]:
    o=run(lags)
    for wl in ('1960','1985'):
        d=o[wl]; b='yes' if d['rmse']<d['bench'] else 'NO'
        print(f"{lags:<5}{wl:<8}{d['rmse']:>8.2f}%{d['bias']:>+8.2f}%{d['corr']:>8.3f}{d['bench']:>8.2f}%{b:>8}")
print("\nReversion gate (max 40yr gap; <0.01 = PASS):")
for lags in [3,12]:
    g=revgate(lags)
    print(f"  VAR({lags}): " + "  ".join(f"{y}={v_:.5f}" for y,v_ in g.items())
          + f"   [{'PASS' if max(g.values())<0.01 else 'CHECK'}]")
