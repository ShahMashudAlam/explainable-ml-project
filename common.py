from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from sklearn.linear_model import Ridge
ROOT=Path(__file__).resolve().parent
A=ROOT/'artifacts'; R=ROOT/'results'
FEATURES=['LIMIT_BAL','PAY_0','PAY_2','PAY_3','PAY_4','PAY_5','PAY_6']+[f'BILL_AMT{i}' for i in range(1,7)]+[f'PAY_AMT{i}' for i in range(1,7)]
CATS=list(range(1,7))
def load(): return joblib.load(A/'bundle.joblib')
def make_lime(bg):
    # Fit quartile cutpoints and empirical marginal distributions on training reference only.
    cuts={i:np.unique(np.quantile(bg[:,i],[.25,.5,.75])) for i in range(bg.shape[1]) if i not in CATS}
    return dict(background=bg,cuts=cuts,kernel_width=.75*np.sqrt(bg.shape[1]),alpha=1.,samples=5000)
def lime_local(b,x,seed):
    cfg=b['lime']; bg=cfg['background']; rng=np.random.default_rng(seed); n=cfg['samples']; d=len(x)
    # Each original feature independently draws from its empirical training marginal.
    neighborhood=np.column_stack([bg[rng.integers(0,len(bg),n),j] for j in range(d)])
    neighborhood[0]=x
    z=np.empty_like(neighborhood)
    for j in range(d):
        if j in CATS: z[:,j]=neighborhood[:,j]==x[j]
        else:
            cuts=cfg['cuts'][j]; z[:,j]=np.searchsorted(cuts,neighborhood[:,j],side='right')==np.searchsorted(cuts,x[j],side='right')
    dist2=((z-1)**2).sum(axis=1); weights=np.exp(-dist2/(2*cfg['kernel_width']**2))
    p=b['model'].predict_proba(neighborhood)[:,1]
    local=Ridge(alpha=cfg['alpha']).fit(z,p,sample_weight=weights)
    return local.coef_,float(local.score(z,p,sample_weight=weights)),float(local.predict(np.ones((1,d)))[0])
def explain(b,x,seed=42):
    x=np.asarray(x,dtype=float).reshape(-1)
    p=float(b['model'].predict_proba(x[None,:])[0,1]); lv,r2,surrogate=lime_local(b,x,seed)
    s=b['shap'](x[None,:]); sv=np.asarray(s.values); base=np.asarray(s.base_values)
    if sv.ndim==3: sv=sv[0,:,1]; base=float(base[0,1])
    else: sv=sv[0]; base=float(base.reshape(-1)[0])
    reconstructed=base+sv.sum()
    lt=np.argsort(-abs(lv),kind='stable')[:3]; st=np.argsort(-abs(sv),kind='stable')[:3]; shared=set(lt)&set(st)
    valid=[i for i in shared if lv[i]!=0 and sv[i]!=0]
    d=dict(probability=p,lime_r2=r2,lime_surrogate=surrogate,shap_baseline=base,shap_reconstructed=float(reconstructed),shap_error=float(abs(p-reconstructed)),agreement=len(shared)/3,directional_agreement=float(np.mean([np.sign(lv[i])==np.sign(sv[i]) for i in valid])) if valid else np.nan,lime_top='; '.join(FEATURES[i] for i in lt),shap_top='; '.join(FEATURES[i] for i in st))
    return d,pd.DataFrame({'feature':FEATURES,'LIME':lv,'SHAP':sv})
