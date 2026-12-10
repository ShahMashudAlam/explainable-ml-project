import joblib,shap
from common import A,make_lime
b=joblib.load(A/'model_stage.joblib'); b['shap']=shap.TreeExplainer(b['model'],data=b['background'][:100],feature_perturbation='interventional',model_output='probability'); b['lime']=make_lime(b['background']); joblib.dump(b,A/'bundle.joblib',compress=3)
