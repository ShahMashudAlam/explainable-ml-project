# Credit Default Explorer
Machine Learning Project 2 — Shah Mashud Alam (10897). Educational model using UCI dataset 350 (Yeh, CC BY 4.0): https://doi.org/10.24432/C55S3H. The uploaded XLS has been converted to the bundled credit.csv; 30,000 rows and 23 candidate predictors, 19 retained. Do not use this application for actual lending decisions.

## Reproduce (Python 3.13)
Create a virtual environment, then run `pip install -r requirements.txt`, `python train.py`, `python evaluate.py`, and `streamlit run app.py`. The app reads artifacts/bundle.joblib; it does not retrain the predictive model. The provided bundle, experiment records and explanation results were actually generated on Python 3.13.5 with the numerical package versions in requirements.txt. The Streamlit dependency is a proposed pin, not tested in the authoring environment. For an inference-only installation, training and evaluation can be skipped. Never load untrusted joblib artifacts.

## Explanation method
The project implements tabular LIME directly rather than using the official `lime` library. It draws 5,000 independently sampled empirical marginal perturbations, encodes category equality or quartile-bin membership, applies exponential locality weights and fits a weighted Ridge surrogate. This is a variant of the LIME algorithm, not identical to LimeTabularExplainer's sampling. SHAP uses the official TreeExplainer with probability output and 100 training reference rows. Both use original feature indices. Saved LIME configuration and SHAP explainer are contained in the bundle. LIME refits only the local surrogate during inference. The first 30 of the fixed random 50 held-out cases are also summarized to reconcile assignment counts.

## Deploy
1. Create a GitHub repository using your own account. Upload the contents of this directory (do not upload .venv, caches, or artifacts/heldout.npz). Keep artifacts/bundle.joblib; it is required for inference. The converted dataset can be omitted from the deployed repository if the README explains retrieval and conversion; include it for reproducibility if permitted under its license.
2. Log into https://share.streamlit.io with GitHub. Create an app from the repository, choose main, app.py, and Python 3.13. If necessary select a compatible available Python version and retrain using that environment.
3. Test the deployed page with a valid observation. Enter the real GitHub and application URLs in the report. Streamlit was not installed in the authoring environment, so end-to-end interface execution and hosting remain unverified.

## Team and AI
ChatGPT assisted with implementation, experimentation and report drafting. Add the actual contributions of every team member, verify the outputs, and confirm whether solo submission is permitted if no other members are involved.
