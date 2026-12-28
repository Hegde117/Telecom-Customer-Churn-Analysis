# Telecom Customer Churn (Python)

**Data:** IBM Telco Customer Churn, 7,043 customers.

**Run:** `pip install -r requirements.txt` then `python churn_analysis.py`

**Findings**
- Overall churn 26.5%.
- Month-to-month 42.7% vs two-year contracts 2.8%.
- First 12 months: 47.4%.
- Electronic check payers: 45.3%.

**Model:** logistic regression (class-balanced), test set: recall 80%, precision 52%, ROC AUC 0.846.

**Recommendation:** offer first-year customers incentives to move to longer contracts.

![Churn by contract](images/churn_by_contract.png)
