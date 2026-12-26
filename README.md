# Bank Customer Churn Prediction — Santander (13.6M customer-months)

> **Problem:** A bank loses about 1% of its customers every 3 months, but its retention team can only contact a few each month. Who should it call?
>
> **Result:** A LightGBM model, tested on a future month it had never seen, finds **49% of leavers in the riskiest 10% of customers** (AUC 0.80, vs 0.68 for a simple business rule).
>
> **Business value:** Contacting only the riskiest ≈5% (about 32,000 customers a month) is worth about **€174k a month** under stated assumptions. Contacting everyone loses money.

**Live app:** _add your Streamlit link here_ · **Summary:** [executive_summary.pdf](executive_summary.pdf)

**Which bank customers will leave in the next 3 months, why, and how many should the retention team contact?**

An end-to-end churn project on **real, anonymised Santander bank data**: SQL data layer, out-of-time model testing, explainability, fairness and drift checks, retention economics, and a Streamlit app the retention team can use.

**Author:** Ashok Kanchuboina · MSc Business Analytics, University of Birmingham

---

## Key results

| | |
|---|---|
| Data | 13,647,309 customer-months, 956,645 customers, 24 products (Jan 2015 – May 2016) |
| Churn rate | about **1% within 3 months** (about 6,500 customers a month) |
| Best model | LightGBM, **AUC 0.80** on an unseen future month (Feb 2016) |
| Top 10% of the list | contains **49% of all churners** (4.9× better than random) |
| Top 1% of the list | **16× better** than random |
| vs. business rule | rule AUC 0.68, reaches 24% of churners in its top 10% |
| Value (base case) | contact the riskiest **≈5%** → about **€170k a month** (stated assumptions) |
| This month | 695,037 customers scored; 7,272 in the "call this month" band |

![Gains and calibration](figures/fig5_calibration_and_gains.png)

## The business problem

A retail bank loses about 4% of its customers a year. The retention team can only call or email a limited number each month, and every contact costs money. The team needs:

1. a **ranked list** of who is most likely to leave,
2. the **reasons** for each customer, so the conversation is relevant, and
3. **how many** customers it is worth contacting.

## Data

[Santander Product Recommendation](https://www.kaggle.com/c/santander-product-recommendation/data) (Kaggle, 2016): a monthly snapshot of each customer's profile and the 24 products they hold.

The data has **no churn column**. I defined churn myself after testing three options:

> **Churn = the customer holds at least one product this month and, 3 months later, has left the file or holds zero products.** Deceased customers are excluded.

| Definition tested | 3-month rate | Decision |
|---|---|---|
| **Leaves the bank** | ≈1.0%, steady | **chosen** |
| Loses payroll account | 1.8%–8.6% | rejected: strong seasonal spikes |
| Becomes inactive | ≈1.6% | rejected: activity flag missing before May 2015 |

**Data issue found:** in July 2015 about 200,000 customers with zero products appear at once. This is an export change, not behaviour, so the population is limited to customers holding at least one product.

## Approach

| Step | Tools | What I did |
|---|---|---|
| 1. Data layer | **DuckDB, SQL** | Staging (cast, translate Spanish columns), labels, point-in-time features in 3 SQL files (`sql/`) |
| 2. Features | SQL window functions | 62 features: profile, 24 product flags, changes over 1/3/6 months, 6-month activity history |
| 3. Validation design | | Train Jul–Oct 2015 · tune on Dec 2015 · **test on Feb 2016** (future month, untouched) |
| 4. Models | **LightGBM, scikit-learn** | Business rule vs logistic regression vs LightGBM; 25% negative sampling with weights |
| 5. Tracking | **MLflow** | Every run's parameters and metrics logged |
| 6. Trust | **SHAP**, isotonic calibration | Per-customer reasons, calibrated probabilities |
| 7. Responsible AI | | Fairness by sex and age, model without sex, PSI drift checks |
| 8. Value | | Retention economics in 3 scenarios → best list size |
| 9. Deployment | **Streamlit** | Retention desk app: ranked list, customer lookup, what-if economics |

## Main findings

1. **Products are the glue.** Customers with 1 product churn at 1.26%; with 5 or more, 0.04%.
2. **Decline comes before exit.** Customers who lost 2+ products in 6 months churn at 2.2%, three times the rate of stable customers.
3. **The first year is critical.** Tenure under 1 year: 2.7% churn; over 10 years: 0.6%.
4. **Surprise:** "active" customers churn more (1.4%) than "inactive" ones (0.6%). Dormant accounts are rarely closed; engaged but unhappy customers actually move.
5. **Model decay is real.** AUC falls from 0.83 (1 month after training) to 0.80 (4 months after), so the model should be retrained monthly.

![SHAP drivers](figures/fig6_shap_drivers.png)

## Retention economics

| Assumption | Conservative | Base | Optimistic |
|---|---|---|---|
| Cost per contact | €10 | €5 | €3 |
| Save rate (contacted churners who stay) | 15% | 25% | 35% |
| Value of a saved customer | €400 | €600 | €900 |
| **Best list size** | 0.2% of customers | **4.7%** | 24% |
| **Net value per month** | €11k | **€174k** | €873k |
| Contacting everyone | −€6.5M | −€2.5M | −€0.1M |

The save rate is an assumption. The model predicts **who will leave**, not **who can be persuaded to stay**. The next step is a randomised test (contact half of the top list, hold back half) to measure the real save rate, followed by an uplift model.

![Retention economics](figures/fig7_retention_economics.png)

## Model card (short)

- **Use:** rank customers for retention offers each month. Not for credit, pricing or any other decision.
- **Training data:** Jul–Oct 2015 snapshots; tuned on Dec 2015; tested on Feb 2016.
- **Performance (Feb 2016):** AUC 0.80, PR-AUC 0.10, recall in top 10% 49%.
- **Fairness:** AUC 0.79 for women vs 0.81 for men; lower for under-25s and over-65s. Removing sex lowers AUC by only 0.002, so **sex should be dropped in production**.
- **Drift:** all key features PSI < 0.05 between training and May 2016 (stable).
- **Limits:** 2015–16 Spanish data; churn inferred from product holdings; no transaction data.
- **Maintenance:** retrain and recalibrate monthly; alert if any key feature PSI > 0.1.

## How to run

```bash
pip install -r requirements.txt
# put train_ver2.csv (from Kaggle) in this folder
jupyter notebook churn_model.ipynb       # first run builds santander.duckdb (about 6 minutes)
streamlit run app/app.py                 # retention desk app (after the notebook has run)
mlflow ui --backend-store-uri sqlite:///mlflow.db   # see logged model runs
```

Needs about 8 GB of RAM.

**The online app uses demo data.** The public app on Streamlit Community Cloud shows **synthetic (invented) customers** made by `app/make_demo_data.py`, so no real bank rows are published. The model results, gains curve and economics are the real aggregate results. On your own computer, after running the notebook, the app switches to the real scored list automatically.

## Repository structure

```
churn_model.ipynb        full analysis (executed, with outputs)
churn_model.py           same code as a script
sql/                     01_staging.sql, 02_labels.sql, 03_features.sql
app/app.py               Streamlit retention desk
app/demo_data/           synthetic demo customers for the public app
app/make_demo_data.py    script that creates the demo data
figures/                 7 charts used in the notebook and README
outputs/                 model results, economics, fairness, drift, risk bands (CSV)
models/lgbm_churn.txt    trained LightGBM model
executive_summary.pdf    one-page summary for a manager
```

The raw Kaggle data and customer-level outputs are **not** included, in line with the Kaggle competition rules. Download the data from Kaggle and run the notebook to recreate everything.
