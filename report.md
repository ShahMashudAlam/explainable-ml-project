# Credit Default Explorer
**Machine Learning — Project 2**  
**Shah Mashud Alam | Student ID: 10897**  
**11 December 2026 | Experimental report; deployment pending**

## 1. Problem and dataset
The project predicts whether a credit card client will default on the next payment, and explains the model's probability of default. The public UCI Default of Credit Card Clients dataset contains 30,000 records from Taiwan and 23 candidate predictors. There are 6,636 defaults (22.12%) and 23,364 non-defaults. The converted source file contains no missing values. We retained 19 inputs: credit limit, six monthly repayment status codes, six bill amounts and six payment amounts. Age, sex, marital status and education were excluded, alongside the identifier. Removing demographic fields limits their direct use but does not guarantee fairness. The historical population and currency (New Taiwan dollars) limit generalizability.

## 2. Modeling workflow and validation
The retained feature matrix has 817 repeated rows beyond the first occurrence of each unique vector. We retained them but grouped identical feature vectors by hash to prevent identical inputs crossing folds. A group-stratified split (seed 42) provided 23,994 training rows and 6,006 test rows. Training-only EDA includes class counts and descriptive statistics. Logistic regression uses one-hot encoding of repayment codes and scaled continuous variables in a fold-fitted pipeline. Both tree models use original numeric inputs. Three-fold group-stratified cross-validation selected hyperparameters using ROC-AUC: logistic regression C in {0.1, 1, 10}; Random Forest trees {30,60}, depth {5,10}, minimum leaf size {10,30}; XGBoost trees {30,60}, depth {3,5}, learning rate {0.03,0.1}. These are 19 candidate configurations and 57 CV fits, excluding final refits. Test metrics were computed only after tuning; the final black-box model was chosen using validation AUC alone.

| Model | CV AUC | Test AUC | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Logistic regression | .7667 | .7602 | .8180 | .6777 | .3398 | .4527 |
| Random Forest | .7815 | .7783 | .8200 | .6834 | .3489 | .4619 |
| XGBoost | .7797 | .7770 | .8202 | .6900 | .3414 | .4567 |

Random Forest (60 trees, depth 10, minimum leaf 30) achieved the highest validation AUC. Its test confusion matrix at threshold .5 was TN=4,461, FP=215, FN=866, TP=464. Average precision was .5555 and Brier score .1349. Compared with logistic regression (C=.1), the test AUC gain was .0181 and accuracy gain .0020. XGBoost (30 trees, depth 5, learning rate .1) had slightly higher accuracy and average precision, but lower validation AUC. The gain supports exploring a black-box model in this educational application, not a claim that its added complexity is justified for lending. Recall remains poor; roughly 65% of defaults are missed at this threshold. No causal or fairness claim follows from these scores.

## 3. Explanation implementation
Both methods explain class 1 probability. The official LIME package could not be installed, so we implemented a transparent tabular LIME variant: 5,000 perturbations are drawn independently from empirical feature marginals in a fixed 1,000-row training reference. Continuous values are represented by whether they share the original observation's quartile bin, and categorical repayment codes by exact equality. The original observation is included. Exponential weights exp(-d²/(2w²)), with w=0.75 sqrt(19), favor nearby points in this binary representation. A weighted Ridge regression (alpha=1) provides coefficients, weighted R² and the surrogate's output at the original observation. This differs from the official library's perturbation sampler, so results should not be described as official LimeTabularExplainer outputs.

SHAP uses the official interventional TreeExplainer on 100 reference rows, in probability space. The baseline is .2365099; adding all 19 signed feature contributions reconstructs the class-1 probability. Absolute error is the difference between reconstructed and actual probability. Feature agreement is the intersection of the two absolute top-three feature sets divided by three. Directional agreement compares signs of shared nonzero features; the reference meanings differ, so sign matching is not causal evidence.

## 4. Explanation evaluation
A fixed seed (2026) selected 50 distinct held-out rows. The first 30 also form the required 30-case subset, resolving the conflicting counts in the instructions.

| Metric | Mean 30 | Median 30 | Mean 50 | Median 50 |
|---|---:|---:|---:|---:|
| LIME weighted R² | .1898 | .1264 | .1530 | .1226 |
| SHAP absolute error | 4.40e-9 | 3.93e-9 | 3.96e-9 | 3.66e-9 |
| Top-3 agreement | .7556 | .6667 | .7533 | .6667 |
| Directional agreement | 1.000 | 1.000 | 1.000 | 1.000 |

Among the 50 cases, 14 share all three features, 35 share two and one shares only one. All 50 have defined directional agreement. Despite strong ranking overlap, mean fidelity is low. The mean absolute difference between the surrogate and model predictions is .0369; the maximum is .1278. SHAP's near-zero reconstruction errors verify numerical additivity, not causal correctness.

### Representative cases
**High fidelity, two shared features (test index 1689).** Actual default=1; model probability=.7267, surrogate=.8545, R²=.8155. All six repayment codes equal 2. Both methods rank PAY_0 and PAY_2 positively; LIME ranks PAY_4 third whereas SHAP ranks PAY_3 third. Persistent delayed repayment plausibly creates a coherent local pattern. Even here the surrogate overestimates the prediction by .1278. No case combined R² above .8 with full three-feature agreement.

**Low fidelity (1665).** Actual default=1; model probability=.1480, surrogate=.1562, R²=.0283. Most repayment codes are -2. LIME and SHAP share PAY_0 and PAY_2 with negative signs; LIME ranks credit limit second among its strongest features whereas SHAP emphasizes PAY_3. The small point-prediction gap does not mean the surrogate fits its neighborhood well. Mixed repayment and payment histories and interactions may contribute to poor fidelity; this is a plausible interpretation, not a demonstrated mechanism.

**Disagreement (3858).** Actual default=0; model probability=.3440, surrogate=.2349, R²=.0473. All bill and payment amounts are zero, but PAY_0=1. Only PAY_AMT1 is shared (positive). LIME emphasizes credit limit and PAY_2, whereas SHAP emphasizes BILL_AMT1 and PAY_AMT2. Independent marginal perturbations may generate implausible combinations for this unusual record, and the methods use distinct references. This limits confidence in the LIME explanation.

### Seed stability
For index 1689, seeds 42–46 all returned PAY_0, PAY_2 and PAY_4 in the same order; overlap with the first seed was 100%. R² values were .8155, .8102, .8050, .8151 and .7925. Surrogate predictions ranged from .8464 to .8575. Rankings were stable for this specific observation, not necessarily the population.

## 5. Application and MLOps
The Streamlit source accepts a single observation with training-observed numeric bounds and valid repayment categories. It displays both class probabilities, the predicted class, signed local bar charts, LIME fidelity and surrogate probability, SHAP baseline/reconstruction/error, ranking and directional agreement and nontechnical caveats. Saved model, reference configuration and SHAP explainer are stored in artifacts/bundle.joblib and loaded via a cached resource. No predictive-model training occurs at inference; fitting the local LIME surrogate is part of explanation. Numerical inference and the complete evaluation were executed successfully in Python 3.13.5. Dependency versions, tuning records, held-out data, source and results are included. The unavailable Streamlit package prevented running the web interface in this environment. GitHub publication and hosted testing are pending; no working public URLs are claimed.

## 6. Team, AI and links
Shah Mashud Alam (10897) provided the dataset and project details. Additional team members and actual individual contributions must be supplied or solo submission approved. ChatGPT assisted with source code, experimental execution, interpretation and report drafting. The student should verify and understand the implementation and findings. GitHub URL: pending publication. Streamlit URL: pending deployment.

## References
Yeh, I.-C. Default of Credit Card Clients. UCI Machine Learning Repository. https://doi.org/10.24432/C55S3H.
Ribeiro, M. T., Singh, S., and Guestrin, C. (2016). Why Should I Trust You? Explaining the Predictions of Any Classifier. KDD. https://doi.org/10.1145/2939672.2939778.
Lundberg, S. M., and Lee, S.-I. (2017). A Unified Approach to Interpreting Model Predictions. NeurIPS. https://arxiv.org/abs/1705.07874.
