# Who should get a retention call?

A retention team can contact one in five customers. How much churn could it identify, and how effective would those calls have to be to cover costs?

**The top fifth of the risk ranking contained half of all observed churners.** On the holdout, that means 187 churners among 281 calls, compared with about 75 under random selection. This is a targeting benchmark. A randomized trial would be needed to measure how many calls actually prevent churn.

## The trade-off

| Contact budget | Contacts | Churners found | Precision | Recall | Lift vs random | Break-even save rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 5% | 70 | 58 | 82.9% | 15.5% | 3.12× | 6.0% |
| 10% | 140 | 109 | 77.9% | 29.1% | 2.93× | 6.4% |
| **20%** | **281** | **187** | **66.5%** | **50.0%** | **2.51×** | **7.5%** |
| 30% | 422 | 244 | 57.8% | 65.2% | 2.18× | 8.6% |

The last column assumes $5 per call and $100 of retained contribution per successful save. Divide total call cost by the contribution from saving every churner reached. At 20%, 15 saves would cover $1,405 in calls. These are hypothetical unit economics.

## Model and evaluation

[IBM Telco](https://github.com/IBM/telco-customer-churn-on-icp4d/tree/master/data) contains 7,043 accounts. A stratified 80/20 split reserves 1,409 for evaluation. Missing total charges are set to zero only after checking tenure. Service count and new-account status are derived before fitting. Scaling, one-hot encoding and logistic regression are fitted on the training set.

| Model | ROC AUC | Average precision | Brier score ↓ |
| --- | ---: | ---: | ---: |
| Training prevalence | .500 | .265 | .195 |
| Logistic regression | .845 | .649 | .137 |

Tenure and monthly charges had the largest mean absolute SHAP values on the log-odds scale. The script checks that contributions sum to each prediction. Associations can reflect contract selection and correlated features. A random split of a single snapshot cannot establish future performance.

## Reproduce

With Python 3.12 in a fresh virtual environment, run the following commands. The script downloads IBM's CSV, prints the tables and runs integrity checks. Pass a local CSV path as the first argument for offline use.

```bash
python -m pip install pandas==2.2.3 scikit-learn==1.8.0 shap==0.54.1
python churn.py
```

[Read the analysis](churn.py) · Built with AI assistance.
