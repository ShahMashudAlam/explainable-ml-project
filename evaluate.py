import numpy as np
import pandas as pd
from common import A,R,load,explain

def main():
    b=load(); test=np.load(A/'heldout.npz'); X=test['X']; y=test['y']; ids=np.random.default_rng(2026).choice(len(X),50,replace=False); rows=[]; weights=[]
    for i in ids:
        d,w=explain(b,X[i]); rows.append(dict(test_index=int(i),actual=int(y[i]),**d)); weights.append(w.assign(test_index=i))
    df=pd.DataFrame(rows); df.to_csv(R/'explanations_50.csv',index=False); df.iloc[:30].to_csv(R/'explanations_30.csv',index=False); pd.concat(weights).to_csv(R/'feature_weights.csv',index=False)
    cols=['lime_r2','shap_error','agreement','directional_agreement']; summaries=[]
    for n in [30,50]: summaries.append(df.iloc[:n][cols].agg(['count','mean','median','std','min','max']).assign(sample=n))
    pd.concat(summaries).to_csv(R/'explanation_summary.csv')
    high=df[df.agreement>=2/3].sort_values('lime_r2',ascending=False).iloc[0]; low=df.drop(high.name).sort_values('lime_r2').iloc[0]; disagree=df.drop([high.name,low.name]).sort_values(['agreement','lime_r2'],ascending=[True,False]).iloc[0]
    cases=pd.DataFrame([high,low,disagree]); cases.insert(0,'case',['highest fidelity with at least two shared features','lowest remaining fidelity','lowest remaining agreement']); cases.to_csv(R/'cases.csv',index=False); pd.DataFrame(X[cases.test_index.astype(int)],columns=w.feature).assign(test_index=cases.test_index.to_numpy()).to_csv(R/'case_inputs.csv',index=False)
    seeds=[]; idx=int(high.test_index); reference=None
    for seed in [42,43,44,45,46]:
        d,w=explain(b,X[idx],seed); top=set(d['lime_top'].split('; ')); reference=top if reference is None else reference; seeds.append(dict(seed=seed,overlap_with_first=len(top&reference)/3,**d))
    pd.DataFrame(seeds).to_csv(R/'seed_stability.csv',index=False)
if __name__=='__main__': main()
