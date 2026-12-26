import nbformat as nbf
nb = nbf.v4.new_notebook(); cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md("""
# Predicting which bank customers will leave — Santander, 13.6M customer-months
**Author:** Ashok Kanchuboina · MSc Business Analytics, University of Birmingham

**Business question.** A retail bank's retention team can contact only a limited number of customers each month. **Which customers are most likely to leave in the next 3 months, why, and how many should the team contact?**

**Data.** Real, anonymised customer data released by **Santander** (Kaggle *Santander Product Recommendation*, 2016): one row per customer per month, January 2015 to May 2016, 13,647,309 rows, 956,645 customers, 24 bank products. The data has **no churn column**, so defining churn is part of the work.

**Approach.**
1. **SQL data layer (DuckDB):** clean and translate the raw file, define churn, build point-in-time features. The three SQL files in `sql/` are the single source of truth.
2. **Models:** business rule vs logistic regression vs LightGBM, trained on Jul–Oct 2015, tuned on Dec 2015, tested on **Feb 2016** (out-of-time), tracked in **MLflow**.
3. **Trust:** calibration, decay over time, SHAP explanations, fairness and drift checks.
4. **Value:** retention economics under stated assumptions → how many customers to contact.
5. **Deployment:** score the latest month (May 2016) and hand a ranked list with reasons to a **Streamlit** retention app.

The executive summary is in section 13.
""")

md("## 1. Setup")
code("""
import warnings; warnings.filterwarnings('ignore')
from pathlib import Path
import duckdb, numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns
import lightgbm as lgb, shap, mlflow
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
from sklearn.isotonic import IsotonicRegression

SEED = 42
RAW = Path('train_ver2.csv') if Path('train_ver2.csv').exists() else Path('train_ver2.csv.zst')   # raw Kaggle file
DB = 'santander.duckdb'
FIG, OUT, MODELS, APP = Path('figures'), Path('outputs'), Path('models'), Path('app/data')
for p in (FIG, OUT, MODELS, APP): p.mkdir(parents=True, exist_ok=True)

sns.set_theme(style='whitegrid', context='notebook')
BLUE, ORANGE, GREY, RED, GREEN = '#1f4e79', '#f28e2b', '#9aa5ad', '#c8432b', '#59a14f'
plt.rcParams.update({'figure.dpi': 110, 'axes.titlesize': 12, 'axes.titleweight': 'bold'})
print('raw file:', RAW, '| duckdb', duckdb.__version__, '| lightgbm', lgb.__version__)
""")

md("""
## 2. SQL data layer
The raw file has 48 text columns with Spanish names. I load it into **DuckDB** (an analytical SQL database that runs on a laptop) and run three SQL files:

| File | What it does |
|---|---|
| `sql/01_staging.sql` | casts, trims and translates every column → `stg_customer_month` (one row per customer per month) |
| `sql/02_labels.sql` | builds the population and the **churn label** |
| `sql/03_features.sql` | builds **point-in-time features** from the snapshot month and the 6 months before it |
""")
code("""
con = duckdb.connect(DB)
con.execute("SET memory_limit='5GB'; SET threads=2;")
compression = ", compression='zstd'" if RAW.suffix == '.zst' else ''
built = 'features' in con.execute('SHOW TABLES').df().name.values
if not built:   # first run: about 6 minutes on a laptop; later runs reuse santander.duckdb
    con.execute(f"CREATE OR REPLACE TABLE raw AS SELECT * FROM read_csv('{RAW}', all_varchar=true, header=true{compression})")
    for f in ['sql/01_staging.sql', 'sql/02_labels.sql', 'sql/03_features.sql']:
        con.execute(Path(f).read_text()); print('ran', f)
else:
    print('tables already built in', DB, '- delete the file to rebuild from the raw CSV')

audit = con.execute(\"\"\"
SELECT count(*) AS rows, count(DISTINCT customer_id) AS customers, min(month) AS first_month, max(month) AS last_month,
       sum(n_products = 0) AS rows_with_no_products, sum(is_deceased) AS rows_flagged_deceased
FROM stg_customer_month\"\"\").df()
audit.T
""")
code("""
monthly = con.execute(\"\"\"
SELECT month, count(*) AS customers, avg(n_products) AS avg_products, avg(CAST(n_products = 0 AS INT)) AS share_no_products
FROM stg_customer_month GROUP BY month ORDER BY month\"\"\").df()
fig, ax = plt.subplots(figsize=(10, 3.6))
ax.bar(monthly.month.dt.strftime('%b-%y'), monthly.customers / 1000, color=[ORANGE if m.month == 7 and m.year == 2015 else '#9db4c0' for m in monthly.month])
ax.set_ylabel('customers (thousands)'); ax.tick_params(axis='x', rotation=45)
ax.set_title('July 2015: about 200,000 customers with no products appear at once')
plt.tight_layout(); plt.savefig(FIG / 'fig1_monthly_customers.png', dpi=150); plt.show()
monthly.assign(month=monthly.month.dt.strftime('%Y-%m')).round(3).T
""")
md("""
**Data audit findings and decisions**
- In **July 2015 about 200,000 customers with zero products** appear in one month, and the average number of products drops from 1.79 to 1.38. This looks like a change in what the bank exported, not real behaviour. **Decision:** the population is customers holding **at least one product**.
- About 35,000 rows are flagged **deceased**. Death is not churn, so these customers are excluded.
- Columns were translated (for example `ind_cno_fin_ult1` → `p_payroll_account`, `antiguedad` → `tenure_months`), and invalid values (negative tenure, `NA` text) became proper nulls.
""")

md("""
## 3. Defining churn
The data has no churn flag. I compared three possible definitions (3-month horizon) and chose, with the business owner, **definition A**:

> **A customer churns if they hold at least one product in the snapshot month and, 3 months later, are missing from the bank's file or hold zero products.**

| Definition | 3-month rate | Why accepted / rejected |
|---|---|---|
| **A. Leaves the bank** | **≈1.0%** | steady every month; ≈4% a year, realistic for a bank |
| B. Loses payroll account | 1.8%–8.6% | jumps to ≈8.5% every Sep–Nov (seasonal or contract effect) |
| C. Active → inactive | ≈1.6% | activity flag is empty before May 2015 |
""")
code("""
rates = con.execute(\"\"\"
SELECT month, count(*) AS customers, sum(churned_3m) AS churners, avg(churned_3m) AS churn_rate
FROM features WHERE churned_3m IS NOT NULL GROUP BY month ORDER BY month\"\"\").df()
fig, ax = plt.subplots(figsize=(9, 3.4))
ax.plot(rates.month.dt.strftime('%b-%y'), rates.churn_rate * 100, marker='o', color=BLUE, lw=2)
for x, y in zip(rates.month.dt.strftime('%b-%y'), rates.churn_rate * 100): ax.annotate(f'{y:.2f}%', (x, y), textcoords='offset points', xytext=(0, 7), ha='center', fontsize=8)
ax.set_ylim(0, 1.4); ax.set_ylabel('3-month churn rate (%)')
ax.set_title('About 1 in 100 customers leaves within 3 months — every month')
plt.tight_layout(); plt.savefig(FIG / 'fig2_churn_rate_by_month.png', dpi=150); plt.show()
rates.assign(month=rates.month.dt.strftime('%Y-%m'), churn_rate=(rates.churn_rate*100).round(2)).set_index('month').T
""")
md("""
**Why this matters for modelling:** with ≈1% churn, a model that predicts "nobody leaves" is 99% accurate and useless. So I judge models by **AUC, precision-recall and how many churners appear in the top of the ranked list**, never by accuracy.
""")

md("""
## 4. What the data says before any model
Load the feature table (one row per customer per snapshot month) and look at churn by the main candidate drivers.
""")
code("""
# cast numbers to 32-bit floats in SQL to keep memory low (6M+ rows); skip Mar/Apr 2016 (no labels, not scored)
CAT = ['sex', 'segment', 'customer_type', 'relation_type', 'join_channel', 'province']
schema = con.execute('DESCRIBE features').df()
select = ', '.join(c if (c in CAT or c in ('month', 'customer_id')) else f'CAST({c} AS FLOAT) AS {c}' for c in schema.column_name)
con.execute("DROP TABLE IF EXISTS raw; CHECKPOINT; SET memory_limit='2GB';")   # raw text copy no longer needed

def load(where):
    d = con.execute(f"SELECT {select} FROM features WHERE {where}").df()
    d['month'] = pd.to_datetime(d.month)
    for c in CAT: d[c] = d[c].fillna('unknown').astype('category')
    return d

# training months: keep every churner and a fixed 25% hash sample of non-churners (same rows on every run)
train_s = load("month <= DATE '2015-10-28' AND (churned_3m = 1 OR hash(customer_id, month) % 4 = 0)")
lab = load("month BETWEEN DATE '2015-11-28' AND DATE '2016-02-28'")      # later labelled months, in full
latest = load("month = DATE '2016-05-28'")                                # scoring month (no label yet)
for d in (train_s, lab): d['churned_3m'] = d.churned_3m.astype(int)
FEAT = [c for c in lab.columns if c not in ('month', 'customer_id', 'churned_3m')]
print(f'train sample: {len(train_s):,} | Nov-15 to Feb-16: {len(lab):,} | May-16 scoring: {len(latest):,} | features: {len(FEAT)}')
""")
code("""
# all labelled months (Jul-15 to Feb-16), aggregated in SQL
def rate_sorted(case_sql, order):
    t = con.execute(f"SELECT {case_sql} AS grp, avg(churned_3m) AS churn_rate, count(*) AS rows FROM features WHERE churned_3m IS NOT NULL GROUP BY 1").df().set_index('grp')
    return t.reindex(order)
views = {
    'Number of products': rate_sorted("CASE WHEN n_products >= 5 THEN '5+' ELSE CAST(n_products AS VARCHAR) END", ['1', '2', '3', '4', '5+']),
    'Change in products over 6 months': rate_sorted(\"\"\"CASE WHEN products_change_6m IS NULL THEN 'no history' WHEN products_change_6m <= -2 THEN '-2 or more'
        WHEN products_change_6m = -1 THEN '-1' WHEN products_change_6m = 0 THEN 'no change' ELSE 'gained' END\"\"\", ['-2 or more', '-1', 'no change', 'gained']),
    'Tenure (years)': rate_sorted(\"\"\"CASE WHEN tenure_months IS NULL THEN 'unknown' WHEN tenure_months < 12 THEN '<1' WHEN tenure_months < 36 THEN '1-3'
        WHEN tenure_months < 60 THEN '3-5' WHEN tenure_months < 120 THEN '5-10' ELSE '10+' END\"\"\", ['<1', '1-3', '3-5', '5-10', '10+']),
    'Active flag': rate_sorted("CASE WHEN is_active = 1 THEN 'active' ELSE 'inactive' END", ['inactive', 'active']),
}
fig, axes = plt.subplots(1, 4, figsize=(15, 3.6), sharey=True)
for ax, (title, t) in zip(axes, views.items()):
    ax.bar(t.index.astype(str), t.churn_rate * 100, color=BLUE)
    for i, v in enumerate(t.churn_rate * 100): ax.text(i, v + 0.05, f'{v:.1f}%', ha='center', fontsize=8)
    ax.set_title(title, fontsize=10); ax.tick_params(axis='x', rotation=30)
axes[0].set_ylabel('3-month churn rate (%)')
fig.suptitle('Customers with one product, shrinking product holdings and short tenure leave most', fontweight='bold', y=1.03)
plt.tight_layout(); plt.savefig(FIG / 'fig3_churn_drivers_eda.png', dpi=150, bbox_inches='tight'); plt.show()
{k: (v.churn_rate * 100).round(2).to_dict() for k, v in views.items()}
""")
md("""
**Readings**
- Churn falls sharply with every extra product: customers with **one product** churn far more than customers with five or more. Product holding is the bank's strongest "glue".
- Customers whose product count **fell** in the last 6 months are much more likely to leave: decline is visible before exit.
- **Surprise:** customers flagged *active* churn more than *inactive* ones. Dormant accounts are rarely closed; they just sit there. Active customers who are unhappy actually move. A churn model must not assume "inactive = at risk".
""")

md("""
## 5. Split strategy: train on the past, test on the future
Random train/test splits would let the model learn from customers' own future months. Instead I split **by time**, as a bank would deploy it:

| Set | Snapshot months | Purpose |
|---|---|---|
| Train | Jul, Aug, Sep, Oct 2015 | learn patterns |
| Validation | Dec 2015 | early stopping and tuning |
| **Test** | **Feb 2016** | final, untouched, out-of-time check |
| Scoring | May 2016 | the "who to call next" list (no label yet) |

Label windows of the training months end by Jan 2016, before the test month starts, so no future information leaks into training. Negatives in the training months are down-sampled to 25% with weight 4, which keeps probabilities on the true scale while making training 4× faster.
""")
code("""
valid = lab[lab.month == '2015-12-28']; test = lab[lab.month == '2016-02-28']
rng = np.random.default_rng(SEED)
w_train = np.where(train_s.churned_3m == 1, 1.0, 4.0)
full = con.execute("SELECT count(*), sum(churned_3m) FROM features WHERE month <= DATE '2015-10-28'").fetchone()
pd.DataFrame({'rows': [full[0], len(train_s), len(valid), len(test)],
              'churners': [int(full[1]), train_s.churned_3m.sum(), valid.churned_3m.sum(), test.churned_3m.sum()]},
             index=['train (full, Jul-Oct 15)', 'train (sampled)', 'validation Dec-15', 'test Feb-16'])
""")

md("""
## 6. Models: rule vs logistic regression vs LightGBM
- **Business rule (baseline):** what a retention team might do without a model: flag customers with one product, falling holdings and an active flag.
- **Logistic regression:** simple, explainable, the traditional bank model.
- **LightGBM:** gradient-boosted trees, the industry standard for tabular data. I try two settings (deeper and shallower trees), stop training when the **validation month (Dec 2015)** stops improving, and pick the setting with the better validation score. The test month is used only once, at the end.

*Lesson from prototyping:* when I first validated on Nov 2015 (the month right after training), the model kept "improving" on November while getting worse on February. Validating on a month further away gives a more honest stopping point.

Every run is logged to **MLflow** (parameters, metrics, model file) in `mlflow.db` (view with `mlflow ui --backend-store-uri sqlite:///mlflow.db`).
""")
code("""
def evaluate(y, p):
    order = np.argsort(-p, kind='stable'); n = len(y); r = {'AUC': roc_auc_score(y, p), 'PR-AUC': average_precision_score(y, p)}
    for k in (0.01, 0.05, 0.10):
        top = order[:int(n * k)]
        r[f'recall top {int(k*100)}%'] = y[top].sum() / y.sum(); r[f'lift top {int(k*100)}%'] = y[top].mean() / y.mean()
    return r

mlflow.set_tracking_uri('sqlite:///mlflow.db'); mlflow.set_experiment('santander-churn')
y_test = test.churned_3m.values; results, scores = {}, {}

# 1) business rule
rule = ((test.n_products == 1).astype(float) + (test.products_change_6m.fillna(0) < 0) + test.is_active) / 3
scores['Business rule'] = rule.values + rng.random(len(rule)) * 1e-6
results['Business rule'] = evaluate(y_test, scores['Business rule'])

# 2) logistic regression
def lr_matrix(d, cols=None, med=None):
    X = pd.get_dummies(d[FEAT], columns=CAT, dtype=float)
    if cols is not None: X = X.reindex(columns=cols, fill_value=0)
    return X, (X.median() if med is None else med)
X_tr, med = lr_matrix(train_s); X_tr = X_tr.fillna(med); scaler = StandardScaler().fit(X_tr)
logit = LogisticRegression(C=0.1, max_iter=3000).fit(scaler.transform(X_tr), train_s.churned_3m, sample_weight=w_train)
X_te, _ = lr_matrix(test, X_tr.columns, med)
scores['Logistic regression'] = logit.predict_proba(scaler.transform(X_te.fillna(med)))[:, 1]
results['Logistic regression'] = evaluate(y_test, scores['Logistic regression'])
with mlflow.start_run(run_name='logistic_regression'):
    mlflow.log_params({'model': 'logistic_regression', 'C': 0.1, 'train_months': 'Jul-Oct 2015', 'neg_sample': 0.25})
    mlflow.log_metrics({k.replace(' ', '_').replace('%', 'pct'): v for k, v in results['Logistic regression'].items()})
""")
code("""
# 3) LightGBM: compare a deeper and a shallower configuration
CONFIGS = {
    'LightGBM (deeper trees)': dict(num_leaves=63, min_child_samples=200, learning_rate=0.06, colsample_bytree=0.7, reg_lambda=5),
    'LightGBM (shallower trees)': dict(num_leaves=31, min_child_samples=500, learning_rate=0.05, colsample_bytree=0.6, reg_lambda=10),
}
gbms = {}
for name, params in CONFIGS.items():
    m = lgb.LGBMClassifier(n_estimators=3000, subsample=0.8, subsample_freq=1, random_state=SEED, verbose=-1, n_jobs=2, **params)
    m.fit(train_s[FEAT], train_s.churned_3m, sample_weight=w_train, eval_set=[(valid[FEAT], valid.churned_3m)],
          eval_metric='auc', callbacks=[lgb.early_stopping(150, verbose=False)])
    gbms[name] = m; scores[name] = m.predict_proba(test[FEAT])[:, 1]; results[name] = evaluate(y_test, scores[name])
    with mlflow.start_run(run_name=name):
        mlflow.log_params({**params, 'best_iteration': m.best_iteration_, 'train_months': 'Jul-Oct 2015', 'valid_month': 'Dec 2015'})
        mlflow.log_metrics({k.replace(' ', '_').replace('%', 'pct'): v for k, v in results[name].items()})
    print(f'{name}: best iteration {m.best_iteration_}')

# choose the configuration on the VALIDATION month only (the test month stays untouched for the final check)
val_auc = {n: roc_auc_score(valid.churned_3m, m.predict_proba(valid[FEAT])[:, 1]) for n, m in gbms.items()}
BEST = max(val_auc, key=val_auc.get)
print('validation AUC (Dec-15):', {k: round(v, 4) for k, v in val_auc.items()}, '-> chosen:', BEST)
model = gbms[BEST]; p_test = scores[BEST]
model.booster_.save_model(str(MODELS / 'lgbm_churn.txt'))
results_table = pd.DataFrame(results).T
results_table.round(3)
""")
md("""
**Reading the results (test month Feb 2016, never seen in training)**
- **LightGBM is the best model (AUC ≈ 0.80).** Its top 10% of customers holds about **half of all churners**, almost 5× better than contacting at random. Its top 1% is about 15× better than random.
- The two LightGBM settings score almost the same, so the choice between them barely matters. The validation month picks one.
- **Logistic regression** is a solid second (AUC ≈ 0.77) and easier to explain. It is a reasonable fallback if a bank's model-risk team prefers simpler models.
- The **business rule** (AUC ≈ 0.68) is far weaker. The gap between the rule and the model is the value the model adds.
- PR-AUC looks small (≈0.08–0.10) because only 1% of customers churn; it is still about 9× the 0.009 a random ranking would get.
""")

md("""
## 7. Does the model hold up over time?
A churn model is used for months after it is trained. I score every later month and track AUC. I also compare the two LightGBM configurations on the validation month vs the test month.
""")
code("""
decay = []
for mo in ['2015-11-28', '2015-12-28', '2016-01-28', '2016-02-28']:
    d = lab[lab.month == mo]
    row = {'month': mo[:7]}
    for name in ['Logistic regression', 'LightGBM (deeper trees)', 'LightGBM (shallower trees)']:
        if name == 'Logistic regression':
            Xd, _ = lr_matrix(d, X_tr.columns, med); p = logit.predict_proba(scaler.transform(Xd.fillna(med)))[:, 1]
        else:
            p = gbms[name].predict_proba(d[FEAT])[:, 1]
        row[name] = roc_auc_score(d.churned_3m, p)
    decay.append(row)
decay = pd.DataFrame(decay).set_index('month')
fig, ax = plt.subplots(figsize=(8, 3.6))
for name, c in zip(decay.columns, [GREY, ORANGE, BLUE]):
    ax.plot(decay.index, decay[name], marker='o', lw=2, color=c, label=name)
ax.set_ylabel('AUC'); ax.set_title('Accuracy fades slowly in the months after training'); ax.legend(frameon=False, fontsize=8)
plt.tight_layout(); plt.savefig(FIG / 'fig4_auc_over_time.png', dpi=150); plt.show()
decay.round(3)
""")
md("""
**Reading:** every model loses a little accuracy each month after training (LightGBM goes from about 0.83 in Nov 2015 to 0.80 in Feb 2016). Customer behaviour and the bank's own data shift over time. This is called **model decay**.

**Operational decision:** retrain monthly, or at least quarterly, and monitor drift (section 11).
""")

md("""
## 8. Can the scores be trusted as probabilities?
Retention economics needs real probabilities ("this customer has a 12% chance of leaving"), not just a ranking. I check **calibration** on the test month and fit an **isotonic calibration** on the validation month, if needed.
""")
code("""
p_valid = model.predict_proba(valid[FEAT])[:, 1]
iso = IsotonicRegression(out_of_bounds='clip').fit(p_valid, valid.churned_3m)
p_test_cal = iso.predict(p_test)
def reliability(p, y, bins=10):
    q = pd.qcut(pd.Series(p).rank(method='first'), bins, labels=False)
    return pd.DataFrame({'predicted': pd.Series(p).groupby(q).mean(), 'actual': pd.Series(y).groupby(q).mean()})
rel_raw, rel_cal = reliability(p_test, y_test), reliability(p_test_cal, y_test)

fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
ax = axes[0]
mx = max(rel_raw.max().max(), rel_cal.max().max()) * 100 * 1.1
ax.plot([0, mx], [0, mx], color=GREY, ls='--', lw=1, label='perfect calibration')
ax.plot(rel_raw.predicted * 100, rel_raw.actual * 100, marker='o', color=ORANGE, label='raw LightGBM')
ax.plot(rel_cal.predicted * 100, rel_cal.actual * 100, marker='o', color=BLUE, label='after isotonic calibration')
ax.set_xlabel('predicted churn % (decile average)'); ax.set_ylabel('actual churn %'); ax.legend(frameon=False, fontsize=8)
ax.set_title('Calibration on the test month (Feb 2016)')
ax = axes[1]
pct = np.arange(1, len(y_test) + 1) / len(y_test) * 100
for name, c, ls in [(BEST, BLUE, '-'), ('Logistic regression', ORANGE, '-'), ('Business rule', GREY, '--')]:
    cap = np.cumsum(y_test[np.argsort(-scores[name], kind='stable')]) / y_test.sum() * 100
    ax.plot(pct, cap, color=c, ls=ls, lw=2, label=f"{name} (AUC {results[name]['AUC']:.2f})")
ax.plot([0, 100], [0, 100], color=GREY, lw=0.8, label='random contact')
ax.set_xlim(0, 40); ax.set_xlabel('% of customers contacted (highest risk first)'); ax.set_ylabel('% of churners reached')
ax.set_title('Gains: share of churners reached by list size'); ax.legend(frameon=False, fontsize=8, loc='lower right')
plt.tight_layout(); plt.savefig(FIG / 'fig5_calibration_and_gains.png', dpi=150); plt.show()
print(f"Brier score raw {brier_score_loss(y_test, p_test):.5f} | calibrated {brier_score_loss(y_test, p_test_cal):.5f}")
""")

md("""
**Reading**
- For 9 out of 10 deciles the predicted and actual churn rates match closely.
- In the riskiest 10% the model **over-predicts a little** (about 5–6% predicted vs 4.4% actual). Part of this is real change: churn fell from 0.99% in Dec 2015 to 0.91% in Feb 2016. The isotonic step, fitted on December, corrects some of it.
- **In production:** recalibrate every month on the latest labelled month.
- The gains chart shows the same story as the table: contacting the riskiest 10% reaches about half of all churners, against 24% for the business rule.
""")

md("""
## 9. Why do customers leave? (SHAP explanations)
SHAP shows how much each feature pushed each customer's risk up or down. This lets the retention team see **reasons per customer**, which a model-risk reviewer would also ask for.
""")
code("""
expl_sample = test.sample(20000, random_state=SEED)
explainer = shap.TreeExplainer(model.booster_)
sv = explainer.shap_values(expl_sample[FEAT])
sv = sv[1] if isinstance(sv, list) else sv
mean_abs = pd.Series(np.abs(sv).mean(axis=0), index=FEAT).sort_values(ascending=False)
top = mean_abs.head(15)[::-1]
fig, ax = plt.subplots(figsize=(8, 5.2))
ax.barh(top.index.str.replace('_', ' '), top.values, color=BLUE)
ax.set_xlabel('mean |SHAP value| (impact on log-odds of churning)')
ax.set_title('Top 15 churn drivers (LightGBM, test month)')
plt.tight_layout(); plt.savefig(FIG / 'fig6_shap_drivers.png', dpi=150); plt.show()
""")
code("""
# direction of the main effects: compare average SHAP for low vs high feature values
direction = []
for f in mean_abs.head(10).index:
    x = expl_sample[f]
    if str(x.dtype) == 'category':
        continue
    hi = x > x.mean()
    direction.append({'feature': f, 'SHAP when high': sv[hi.values, FEAT.index(f)].mean(), 'SHAP when low': sv[~hi.values, FEAT.index(f)].mean()})
pd.DataFrame(direction).set_index('feature').round(3)
""")
md("""
**Main drivers in plain English (see the table above for direction)**
- **Number of products is by far the strongest driver.** Every extra product lowers risk. A low minimum over the last 6 months, or a fall in products, raises it.
- **Tenure:** newer customers leave more. The first year is when loyalty is won or lost.
- **Engagement over the last 6 months** (how many months the customer was active) matters more than the activity flag today.
- **Who the customer is:** income, relationship type, region and the channel they joined through all shift risk. Join channel and region are levers for the acquisition team, not only for retention.
- **Specific products:** direct debits and the main current account act as anchors. Customers who pay bills through the bank rarely leave.
""")

md("""
## 10. What is it worth? Retention economics
The data contains no costs, so I state the assumptions and test three scenarios. For a list of the top *k* customers in the test month:

*Value = churners in the list × save rate × value of a saved customer − k × cost per contact*

| Assumption | Conservative | Base | Optimistic |
|---|---|---|---|
| Cost per contact (call or email + small incentive) | €10 | €5 | €3 |
| Share of contacted churners who stay (save rate) | 15% | 25% | 35% |
| Value of a saved customer (about 3 years of margin) | €400 | €600 | €900 |

The save rate is the biggest unknown. It can only be measured with a randomised retention test.
""")
code("""
SCEN = {'Conservative': dict(cost=10, save=0.15, value=400), 'Base': dict(cost=5, save=0.25, value=600), 'Optimistic': dict(cost=3, save=0.35, value=900)}
order = np.argsort(-p_test, kind='stable'); cum_churn = np.cumsum(y_test[order]); N = len(y_test)
ks = np.unique(np.linspace(100, N, 2000).astype(int))
curves, econ = {}, []
for name, s in SCEN.items():
    v = cum_churn[ks - 1] * s['save'] * s['value'] - ks * s['cost']
    curves[name] = v; best = ks[np.argmax(v)]
    econ.append({'scenario': name, 'best list size': best, 'share of customers': best / N, 'churners reached': cum_churn[best - 1],
                 'share of churners': cum_churn[best - 1] / y_test.sum(), 'net value (EUR)': v.max(),
                 'value if contacting top 1% (EUR)': cum_churn[int(N*0.01) - 1] * s['save'] * s['value'] - int(N*0.01) * s['cost'],
                 'value if contacting everyone (EUR)': cum_churn[-1] * s['save'] * s['value'] - N * s['cost']})
econ = pd.DataFrame(econ).set_index('scenario')
fig, ax = plt.subplots(figsize=(9, 4))
for (name, v), c in zip(curves.items(), [RED, BLUE, GREEN]):
    ax.plot(ks / N * 100, v / 1000, color=c, lw=2, label=name)
    b = econ.loc[name, 'best list size']; ax.scatter([b / N * 100], [econ.loc[name, 'net value (EUR)'] / 1000], color=c, zorder=5)
vis = ks / N <= 0.25; lo = min(v[vis].min() for v in curves.values()); hi = max(v[vis].max() for v in curves.values())
ax.axhline(0, color=GREY, lw=0.8); ax.set_xlim(0, 25); ax.set_ylim(lo / 1000 * 1.05, hi / 1000 * 1.15)
ax.set_xlabel('% of customers contacted (highest risk first)'); ax.set_ylabel('net value per month (EUR thousands)')
ax.set_title('Value peaks with a short, high-risk list, then falls'); ax.legend(frameon=False)
plt.tight_layout(); plt.savefig(FIG / 'fig7_retention_economics.png', dpi=150); plt.show()
econ.round(3)
""")
md("""
**Reading:** in every scenario the value curve rises, peaks, and then falls. The best list is a small share of the customer base (see the table), because most customers further down the list would never have left. **Contacting everyone loses money in every scenario.** The model's job is to make the short list good enough to pay for itself.

**Honest caveat:** the model predicts *who will leave*, not *who can be persuaded to stay*. Some high-risk customers will leave whatever the bank does. The next step is a **randomised retention test** (contact half of the top list, hold back half) to measure the real save rate. After that, an **uplift model** can target only the persuadable customers.
""")

md("""
## 11. Responsible use: fairness and drift checks
**Fairness.** The model must work about equally well across groups, and it should not lean on sensitive attributes. I check performance by sex and age band, and I measure how much accuracy the model loses if sex is removed.

**Drift.** I compare feature distributions in the training months with the latest month (May 2016) using the **Population Stability Index (PSI)**. As a rule of thumb, below 0.1 is stable, 0.1–0.25 needs watching, and above 0.25 is a significant shift.
""")
code("""
test_eval = test.assign(p=p_test, age_band=pd.cut(test.age, [0, 25, 35, 50, 65, 200], labels=['<25', '25-34', '35-49', '50-64', '65+']))
cut10 = np.quantile(p_test, 0.90)
def group_perf(g):
    return pd.Series({'customers': len(g), 'churn rate': g.churned_3m.mean(), 'AUC': roc_auc_score(g.churned_3m, g.p) if g.churned_3m.nunique() > 1 else np.nan,
                      'share flagged (top 10%)': (g.p >= cut10).mean(), 'recall in top 10%': ((g.p >= cut10) & (g.churned_3m == 1)).sum() / max(g.churned_3m.sum(), 1)})
fair = pd.concat({'sex': test_eval.groupby('sex', observed=True).apply(group_perf), 'age band': test_eval.groupby('age_band', observed=True).apply(group_perf)})
# model without sex
FEAT_NS = [f for f in FEAT if f != 'sex']
m_ns = lgb.LGBMClassifier(n_estimators=model.best_iteration_, subsample=0.8, subsample_freq=1, random_state=SEED, verbose=-1, n_jobs=2, **CONFIGS[BEST])
m_ns.fit(train_s[FEAT_NS], train_s.churned_3m, sample_weight=w_train)
auc_ns = roc_auc_score(y_test, m_ns.predict_proba(test[FEAT_NS])[:, 1])
print(f"Test AUC with sex: {results[BEST]['AUC']:.4f} | without sex: {auc_ns:.4f}")
fair.round(3)
""")
code("""
def psi(expected, actual, bins=10):
    e, a = pd.Series(expected).dropna(), pd.Series(actual).dropna()
    if e.nunique() <= 12:   # discrete or binary feature: compare category shares
        pe = e.value_counts(normalize=True); pa = a.value_counts(normalize=True).reindex(pe.index, fill_value=0)
        pe, pa = np.clip(pe.values, 1e-4, None), np.clip(pa.values, 1e-4, None)
        return float(np.sum((pa - pe) * np.log(pa / pe)))
    edges = np.unique(np.quantile(e, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3: return np.nan
    edges[0], edges[-1] = -np.inf, np.inf
    pe = np.histogram(e, edges)[0] / len(e); pa = np.histogram(a, edges)[0] / len(a)
    pe, pa = np.clip(pe, 1e-4, None), np.clip(pa, 1e-4, None)
    return float(np.sum((pa - pe) * np.log(pa / pe)))
num_feats = [f for f in mean_abs.head(15).index if f not in CAT]
ref = load("month <= DATE '2015-10-28' AND hash(customer_id, month) % 20 = 1")   # unbiased 5% sample of training months
drift = pd.DataFrame({'PSI train vs May-16': {f: psi(ref[f], latest[f]) for f in num_feats}}).sort_values('PSI train vs May-16', ascending=False)
drift['status'] = pd.cut(drift['PSI train vs May-16'], [-1, 0.1, 0.25, 10], labels=['stable', 'watch', 'shifted'])
p_train_sample = model.predict_proba(ref[FEAT])[:, 1]
p_latest = model.predict_proba(latest[FEAT])[:, 1]
print(f'Score PSI (train vs May-16): {psi(p_train_sample, p_latest):.3f}')
drift.round(3)
""")

md("""
**Readings**
- **Removing sex costs nothing:** test AUC is practically unchanged without it (see the printout). **Recommendation:** drop sex from the production model.
- The model works a little better for men than women and for middle-aged customers than for the youngest and oldest. These gaps should be monitored, and staff should not use the score for decisions other than retention offers.
- **Drift is low:** no feature passes the 0.1 PSI "watch" level between the training months and May 2016, and the score distribution is stable. The model is safe to use for May, with monthly monitoring.
""")

md("""
## 12. Deployment: this month's retention list
I score the latest month (**May 2016**) with the calibrated model. Each customer gets a churn probability, a risk band and their top three SHAP reasons in plain words. The output feeds the **Streamlit retention app** (`app/app.py`) and the Tableau dashboard.
""")
code("""
REASON = {
    'n_products': 'holds few products', 'products_change_6m': 'product count fell over 6 months', 'products_change_3m': 'product count fell over 3 months',
    'min_products_6m': 'product holding dipped recently', 'max_products_6m': 'held more products before', 'n_products_6m_ago': 'held more products 6 months ago',
    'n_products_1m_ago': 'held more products last month', 'n_products_3m_ago': 'held more products 3 months ago',
    'tenure_months': 'short time with the bank', 'left_primary_flags_6m': 'stopped being a primary customer recently', 'age': 'age profile', 'months_active_6m': 'activity pattern over 6 months',
    'months_present_6m': 'short or broken history', 'household_income': 'income profile', 'is_active': 'activity flag',
    'join_channel': 'joined through a high-churn channel', 'segment': 'customer segment', 'products_dropped_3m': 'dropped products in last 3 months',
    'p_direct_debit': 'no direct debits', 'p_payroll': 'salary not paid in', 'p_payroll_account': 'no payroll account',
    'p_long_term_deposit': 'deposit holding', 'p_short_term_deposit': 'short-term deposit holding', 'p_current_account': 'current account only',
    'p_e_account': 'e-account holding', 'p_particular_account': 'particular account holding', 'activity_change_3m': 'activity changed in 3 months',
    'customer_type': 'customer type', 'relation_type': 'relationship status', 'province': 'region', 'is_new_customer': 'new customer',
}
p_latest_cal = np.clip(iso.predict(p_latest), 0.0005, 0.99)   # never show 0% or 100%
latest_out = latest[['customer_id', 'age', 'tenure_months', 'segment', 'n_products', 'products_change_6m', 'is_active', 'p_direct_debit', 'p_payroll']].copy()
latest_out['churn_probability'] = p_latest_cal
latest_out['risk_rank'] = latest_out.churn_probability.rank(ascending=False, method='first').astype(int)
q99, q97, q90 = np.quantile(p_latest_cal, [0.99, 0.97, 0.90])
latest_out['risk_band'] = np.select([p_latest_cal >= q99, p_latest_cal >= q97, p_latest_cal >= q90], ['1 - Call this month', '2 - Offer / email', '3 - Watch'], '4 - Low')
top_list = latest_out.nsmallest(20000, 'risk_rank')
sv_top = explainer.shap_values(latest.set_index('customer_id').loc[top_list.customer_id, FEAT])
sv_top = sv_top[1] if isinstance(sv_top, list) else sv_top
X_top = latest.set_index('customer_id').loc[top_list.customer_id, FEAT]
def reason(f, v):
    if f.startswith('p_'):   # product flags: say whether the customer has it
        name = f[2:].replace('_', ' ')
        return f'no {name}' if v == 0 else f'has {name}'
    return REASON.get(f, f.replace('_', ' '))
reasons = [', '.join(reason(FEAT[j], X_top.iloc[i, j]) for j in np.argsort(-row)[:3]) for i, row in enumerate(sv_top)]
top_list = top_list.assign(top_reasons=reasons)
top_list.to_parquet(APP / 'retention_list_may2016.parquet', index=False)
band_summary = latest_out.groupby('risk_band').agg(customers=('customer_id', 'size'), avg_probability=('churn_probability', 'mean'))
band_summary['expected_churners'] = band_summary.customers * band_summary.avg_probability
print(f"Scored {len(latest_out):,} customers in May 2016; expected churners in next 3 months ≈ {latest_out.churn_probability.sum():,.0f}")
band_summary.round(4)
""")

md("""
## 13. Executive summary
- **Churn is rare but steady.** About **1% of customers leave within 3 months** (about 6,500 a month, roughly 4% a year). Churn was defined from the data: holds products today, gone or holding zero products in 3 months.
- **The model finds most leavers in a short list.** A LightGBM model trained on Jul–Oct 2015 and tested on Feb 2016 (AUC 0.80) ranks customers so that the **top 10% contains 49% of all churners** and the top 1% is **16× better than random**. It clearly beats a business rule (AUC 0.68) and logistic regression (AUC 0.77).
- **Why customers leave:** few products and a falling product count, short tenure (under 1 year: 2.7% churn vs 0.6% for 10+ years), and weakening engagement. Direct debits and the main current account anchor customers.
- **Value:** under the base assumptions (€5 per contact, 25% save rate, €600 per saved customer), the best list is the **riskiest ≈5% of customers (about 32,000 people a month)**. That list reaches about 36% of churners and is worth about **€170k a month**. The best size ranges from 0.2% to 24% across scenarios. **Contacting everyone loses money in every scenario.**
- **Trust:** the model is calibrated, explained per customer with SHAP, and checked for fairness by sex and age (dropping sex costs almost nothing). AUC fades from 0.83 to 0.80 over 4 months and drift is low (all PSI < 0.05), so **monthly retraining and drift monitoring** are enough.
- **This month:** 695,037 customers scored for May 2016; about 7,100 are expected to leave in the next 3 months. 7,272 are in the "call this month" band, with an average risk of 18%.
- **Next step:** a randomised retention test on the top list, to measure the real save rate and build an uplift model.

## 14. Limitations
- Anonymised Spanish bank data from 2015–16; behaviour and products may differ today and in the UK.
- Churn is inferred from product holdings, not from a recorded account closure.
- Costs, margins and save rates are assumptions; the economics show the decision logic, not proven savings.
- No transaction-level data (balances, card spend), which real banks would add and which would likely improve the model.
""")

md("## 15. Exports for the app and Tableau")
code("""
results_table.to_csv(OUT / 'model_results.csv'); decay.to_csv(OUT / 'auc_over_time.csv'); econ.to_csv(OUT / 'retention_economics.csv')
fair.to_csv(OUT / 'fairness_checks.csv'); drift.to_csv(OUT / 'drift_psi.csv'); rates.to_csv(OUT / 'churn_rate_by_month.csv', index=False)
mean_abs.rename('mean_abs_shap').to_csv(OUT / 'shap_importance.csv')
gains = pd.DataFrame({'pct_contacted': ks / N * 100, 'pct_churners_reached': cum_churn[ks - 1] / y_test.sum() * 100,
                      **{f'value_{k.lower()}_eur': v for k, v in curves.items()}})
gains.to_csv(OUT / 'gains_and_value_curve.csv', index=False); gains.to_parquet(APP / 'gains_and_value_curve.parquet', index=False)
band_summary.to_csv(OUT / 'risk_bands_may2016.csv')
pd.Series({'test_auc': results[BEST]['AUC'], 'recall_top10': results[BEST]['recall top 10%'],
           'lift_top10': results[BEST]['lift top 10%'], 'customers_scored': len(latest_out),
           'test_churn_rate': y_test.mean(), 'test_customers': len(y_test), 'test_churners': int(y_test.sum())}).to_json(APP / 'model_summary.json')
print(sorted(p.name for p in OUT.iterdir())); print(sorted(p.name for p in APP.iterdir()))
""")

nb['cells'] = cells
nb.metadata['kernelspec'] = {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}
nbf.write(nb, 'churn_model.ipynb'); print('cells', len(cells))
