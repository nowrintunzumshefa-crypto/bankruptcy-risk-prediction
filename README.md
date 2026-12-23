## Corporate Bankruptcy Risk Prediction

Course: MIS444 — Predictive Analytics in Business

Author: Nowrin Tunzum Shefa · [23204175]

Problem type: Binary classification (bankrupt = 1, non-bankrupt = 0)

 Project Overview

Only a small share of companies go bankrupt, but each failure can cause serious financial loss. This project uses financial ratios and machine learning to estimate which companies are at risk of bankruptcy.

Dataset
Source: Taiwanese Bankruptcy Prediction, UCI Machine Learning Repository (Taiwan Economic Journal, 1999–2009)

File used: data.csv (6,819 companies, 95 financial ratios)

Target: Bankrupt? (220 bankrupt companies, 3.2%)

Workflow
#	Step	What was done
1.Data collection	Loaded data.csv with pandas and cleaned column names

2.Preprocessing	Checked duplicates and missing values, removed a constant column, stratified 70/30 train-test split, capped extreme values (1st/99th percentile), StandardScaler

3.	EDA	Class balance, summary statistics, boxplots, histograms, correlation heatmaps
4.	Feature selection	Removed highly correlated ratios (|r| > 0.90), then kept ratios chosen by at least 2 of Mutual Information, Random Forest importance and LASSO (21 ratios)
5. Model building	Logistic Regression, Decision Tree, Random Forest
6.	Optimization	GridSearchCV with stratified 5-fold cross-validation, scored on ROC-AUC
7.	Evaluation	Accuracy, Precision, Recall, F1, ROC-AUC, confusion matrices, ROC curves, threshold analysis
8.	Interpretability	Odds ratios, feature importance, decision tree rules
 Key Design Decisions
Imbalanced data: a model that always predicts "non-bankrupt" is 96.8% accurate but catches no bankruptcies, so Recall, Precision, F1 and ROC-AUC are reported. All three models use class_weight='balanced'.
No leakage from the test set: capping limits, scaling, feature selection and tuning use training data only.
Outliers: only mildly capped, because extreme ratios can be real signs of financial distress.
Results (test set, tuned models)
Metric	Logistic Regression	Decision Tree	Random Forest
Accuracy	86.36%	88.81%	96.38%
Precision	17.43%	19.48%	43.33%
Recall	86.36%	78.79%	39.39%
F1-score	29.01%	31.23%	41.27%
ROC-AUC	0.9387	0.9164	0.9404
Cross-validation ROC-AUC	0.9351	0.8980	0.9401



Important predictors: Persistent EPS in the Last Four Seasons, Borrowing dependency, Retained Earnings to Total Assets, Debt ratio %, Continuous interest rate (after tax)

Business Recommendations
Who should use the model: Credit risk teams, corporate lenders at banks, and institutional equity investors evaluating solvency before lending, renewing credit lines, or investing.

What to do when a company is flagged:

Treat it as an early warning, not an automatic rejection.

Send the account to a human analyst to review key ratios (Net Income to Total Assets, ROA, Debt Ratio %, and Interest Coverage) alongside cash flow trends, upcoming debt maturities, management quality, and industry conditions.

If risk holds up, place the company on a watchlist, tighten loan covenants, require stronger collateral, lower credit limits, or gradually reduce investment exposure.

Which error matters more and why:

False Negatives (missing a real bankruptcy) matter far more than False Positives (flagging a healthy company).

Missing a real failure can wipe out loan principal or equity, outweighing profits from many healthy accounts.

A False Positive mainly costs extra analyst review time or delays a deal.

Because only 3.2% of companies in the dataset went bankrupt, prioritizing Recall matters more than chasing raw accuracy.
 Limitations
The data covers Taiwanese companies from 1999 to 2009, so results may not apply to other countries or periods.
There are few bankrupt companies (66 in the test set), so the metrics can change noticeably with a different split.
Only financial ratios are used; economic conditions and management factors are not included.
The results show associations, not causes.
future Improvements

Test on newer data, try SMOTE and Gradient Boosting, tune the decision threshold with cross-validation, and use SHAP to explain individual predictions.

How to Run
Open Bankruptcy_Risk_Prediction_Project.ipynb in Google Colab or Jupyter.
Upload data.csv (Colab file panel or Google Drive).
Run all cells.

Libraries: pandas, numpy, matplotlib, seaborn, scikit-learn

 Repository Structure
 
├── Bankruptcy_Risk_Prediction_Project.ipynb

├── data.csv

└── README.md

References

UCI dataset page

scikit-learn documentation
