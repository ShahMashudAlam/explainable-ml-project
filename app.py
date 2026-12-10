import numpy as np
import streamlit as st
import matplotlib.pyplot as plt
from common import A,FEATURES,CATS,load,explain
st.set_page_config(page_title='Credit Default Explorer',layout='wide')
st.title('Credit Default Explorer')
st.caption('Educational model based on historical Taiwanese credit card data. Not a lending decision tool.')
@st.cache_resource
def bundle(): return load()
if not (A/'bundle.joblib').exists(): st.error('Saved artifacts missing. Run train.py locally and upload artifacts/bundle.joblib.'); st.stop()
b=bundle(); st.write('Model:',b['name']); st.write('All amounts are in New Taiwan dollars. Repayment status codes follow the UCI dataset.')
with st.form('observation'):
    x=[]; columns=st.columns(3)
    for i,name in enumerate(FEATURES):
        with columns[i%3]:
            if i in CATS: x.append(st.selectbox(name,b['categories'][i],help='-2: no consumption; -1: paid duly; 0: revolving credit; positive: months of delay.'))
            else: x.append(st.number_input(name,min_value=float(b['minimum'][i]),max_value=float(b['maximum'][i]),value=float(b['median'][i]),step=1.0))
    submitted=st.form_submit_button('Predict and explain')
if submitted:
    if not np.isfinite(x).all(): st.error('Enter finite values.'); st.stop()
    d,w=explain(b,x); p=d['probability']; st.metric('Probability of default',f'{p:.2%}'); st.write(f'No default: {1-p:.2%}. Predicted class: '+('Default' if p>=.5 else 'No default'))
    for c,method in zip(st.columns(2),['LIME','SHAP']):
        with c:
            top=w.loc[w[method].abs().nlargest(10).index].sort_values(method); fig,ax=plt.subplots(figsize=(6,4)); ax.barh(top.feature,top[method],color=['#b54444' if a>0 else '#327e88' for a in top[method]]); ax.set_title(method+' — class 1'); ax.set_xlabel('Local coefficient' if method=='LIME' else 'Probability contribution'); st.pyplot(fig); plt.close(fig)
    st.subheader('Explanation diagnostics (default probability)'); st.json({k:(None if isinstance(v,float) and not np.isfinite(v) else v) for k,v in d.items()})
    st.write('SHAP apportions the difference between baseline and predicted probability. LIME approximates the model near this input; its coefficients describe locally active feature conditions. Low fidelity weakens confidence in LIME. Positive values point toward higher modeled default risk, not causal effects. Directional overlap compares signs, not equal effects. Historical data, correlated features and artificial perturbations limit these explanations.')
    for m in ['LIME','SHAP']:
        row=w.loc[w[m].abs().idxmax()]; st.write(f'{m}: {row.feature} is the strongest local feature; its contribution/coefficient is {row[m]:+.4f}.')
