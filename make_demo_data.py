"""Create a SYNTHETIC demo dataset for the public Streamlit app.

No row comes from the Santander data. Every customer here is invented:
IDs are made up, and each column is drawn at random from simple distributions.
Only overall shapes (the risk curve and how often each reason appears) follow
the real model's aggregate results, so the demo looks realistic.
Run after the notebook:  python app/make_demo_data.py
"""
from pathlib import Path
import numpy as np
import pandas as pd

APP = Path(__file__).parent
real = pd.read_parquet(APP / "data/retention_list_may2016.parquet")   # used for aggregates only
rng = np.random.default_rng(2026)
N = len(real)  # same list length as the real top list (20,000)

# 1) risk curve: 25 quantiles of the real probabilities, smoothed and interpolated, plus noise
q = np.linspace(0, 1, 25)
curve = np.quantile(np.sort(real.churn_probability.values)[::-1], q)
rank = np.arange(1, N + 1)
p = np.interp(rank / N, q, np.sort(curve)[::-1]) * rng.normal(1, 0.03, N)
p = np.clip(np.sort(p)[::-1], 0.005, 0.95)

# 2) reasons: frequency of each reason text in the real list (an aggregate count)
freq = real.top_reasons.value_counts(normalize=True).head(40)
reasons = rng.choice(freq.index.values, size=N, p=freq.values / freq.values.sum())

# 3) profile columns: random, loosely tied to risk so the demo makes sense
n_products = np.where(rng.random(N) < 0.75, 1, rng.integers(2, 4, N))
demo = pd.DataFrame({
    "customer_id": [f"DEMO-{i:05d}" for i in rng.permutation(N) + 1],
    "age": rng.integers(19, 80, N),
    "tenure_months": np.round(rng.gamma(1.6, 18, N)).clip(0, 240),
    "segment": rng.choice(["individual", "graduate", "vip"], N, p=[0.62, 0.33, 0.05]),
    "n_products": n_products,
    "products_change_6m": np.where(rng.random(N) < 0.45, -rng.integers(1, 4, N), 0),
    "is_active": (rng.random(N) < 0.6).astype(int),
    "p_direct_debit": (rng.random(N) < 0.2).astype(int),
    "p_payroll": (rng.random(N) < 0.05).astype(int),
    "churn_probability": p,
    "risk_rank": rank,
    "top_reasons": reasons,
})
cut1, cut2 = (real.risk_band == "1 - Call this month").sum(), (real.risk_band <= "2 - Offer / email").sum()
demo["risk_band"] = np.select([rank <= cut1, rank <= cut2], ["1 - Call this month", "2 - Offer / email"], "3 - Watch")

out = APP / "demo_data"
out.mkdir(exist_ok=True)
demo.to_parquet(out / "retention_list_demo.parquet", index=False)
# aggregate files (no customer rows) are copied as they are
for f in ["gains_and_value_curve.parquet", "model_summary.json"]:
    (out / f).write_bytes((APP / "data" / f).read_bytes())
print(f"wrote {len(demo):,} synthetic customers to {out}")
