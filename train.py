import json, argparse
import numpy as np
import pandas as pd
import joblib, shap

from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import roc_auc_score, average_precision_score, accuracy_score, precision_score, recall_score, f1_score, brier_score_loss, confusion_matrix
from pathlib import Path
A=Path(__file__).resolve().parent/'artifacts'; R=A.parent/'results'
FEATURES=['LIMIT_BAL','PAY_0','PAY_2','PAY_3','PAY_4','PAY_5','PAY_6']+[f'BILL_AMT{i}' for i in range(1,7)]+[f'PAY_AMT{i}' for i in range(1,7)]
CATS=list(range(1,7))


def main():
    A.mkdir(exist_ok=True); R.mkdir(exist_ok=True)
    parser=argparse.ArgumentParser(); parser.add_argument('--csv',default=str(A.parent/'credit.csv')); args=parser.parse_args()
    raw=pd.read_csv(args.csv); x=raw[FEATURES]
    y=raw['default payment next month'] if 'default payment next month' in raw else raw['default.payment.next.month'] if 'default.payment.next.month' in raw else raw['Y']
    x=x.apply(pd.to_numeric,errors='raise'); y=pd.to_numeric(y,errors='raise').astype(int)
    assert len(x)>=25000 and set(y.unique())=={0,1} and not x.isna().any().any()
    # Group identical feature vectors so identical records cannot cross the test boundary.
    from sklearn.model_selection import StratifiedGroupKFold
    groups=pd.util.hash_pandas_object(x,index=False).to_numpy()
    tr,te=next(StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=42).split(x,y,groups))
    X=x.iloc[tr].to_numpy(); Y=y.iloc[tr].to_numpy(); T=x.iloc[te].to_numpy(); Z=y.iloc[te].to_numpy()
    pd.DataFrame(X,columns=FEATURES).describe().to_csv(R/'training_eda.csv'); pd.Series(Y).value_counts().to_csv(R/'training_class_counts.csv')
    prep=ColumnTransformer([('categorical',OneHotEncoder(handle_unknown='ignore'),CATS),('numeric',StandardScaler(),[i for i in range(len(FEATURES)) if i not in CATS])])
    specs={'Logistic Regression':(make_pipeline(prep,LogisticRegression(max_iter=2000)),{'logisticregression__C':[.1,1,10]}),'Random Forest':(RandomForestClassifier(random_state=42,n_jobs=1),{'n_estimators':[30,60],'max_depth':[5,10],'min_samples_leaf':[10,30]}),'XGBoost':(XGBClassifier(random_state=42,n_jobs=1,eval_metric='logloss',tree_method='hist'),{'n_estimators':[30,60],'max_depth':[3,5],'learning_rate':[.03,.1]})}
    records=[]; models={}; val={}
    cv=StratifiedGroupKFold(n_splits=3,shuffle=True,random_state=42)
    for name,(model,grid) in specs.items():
        search=GridSearchCV(model,grid,scoring='roc_auc',cv=cv,n_jobs=2,return_train_score=True); search.fit(X,Y,groups=groups[tr]); models[name]=search.best_estimator_; val[name]=float(search.best_score_)
        pd.DataFrame(search.cv_results_).to_csv(R/(name.replace(' ','_')+'_cv.csv'),index=False)
        p=search.predict_proba(T)[:,1]; pred=p>=.5
        records.append(dict(model=name,cv_auc=search.best_score_,test_auc=roc_auc_score(Z,p),average_precision=average_precision_score(Z,p),accuracy=accuracy_score(Z,pred),precision=precision_score(Z,pred,zero_division=0),recall=recall_score(Z,pred),f1=f1_score(Z,pred),brier=brier_score_loss(Z,p),confusion_matrix=confusion_matrix(Z,pred).tolist(),params=search.best_params_))
    chosen=max(['Random Forest','XGBoost'],key=val.get); model=models[chosen]; rng=np.random.default_rng(42); bg=X[rng.choice(len(X),min(1000,len(X)),replace=False)]; sb=bg[:100]
    (R/'metrics.json').write_text(json.dumps(dict(selected=chosen,train_n=len(X),test_n=len(T),models=records),indent=2)); print(chosen,records)
    joblib.dump(dict(model=model,background=bg,name=chosen,minimum=X.min(axis=0),maximum=X.max(axis=0),median=np.median(X,axis=0),categories={i:np.unique(X[:,i]).tolist() for i in CATS}),A/'model_stage.joblib',compress=3); np.savez_compressed(A/'heldout.npz',X=T,y=Z)
    explainer=shap.TreeExplainer(model,data=sb,feature_perturbation='interventional',model_output='probability')
    from common import make_lime
    lime_artifact=make_lime(bg)
    b=dict(model=model,shap=explainer,lime=lime_artifact,background=bg,name=chosen,minimum=X.min(axis=0),maximum=X.max(axis=0),median=np.median(X,axis=0),categories={i:np.unique(X[:,i]).tolist() for i in CATS})
    joblib.dump(b,A/'bundle.joblib',compress=3); np.savez_compressed(A/'heldout.npz',X=T,y=Z)

if __name__=='__main__': main()
