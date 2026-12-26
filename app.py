"""Retention desk: a small Streamlit app on top of the Santander churn model.

Run locally:   streamlit run app/app.py
On your own computer (after running the notebook) it reads the real files in app/data/.
Online (Streamlit Community Cloud) those files are not in the repository, so it uses
app/demo_data/: SYNTHETIC customers made by app/make_demo_data.py (no real rows).
Files:
  retention_list_may2016.parquet  top 20,000 customers by churn risk, with plain-English reasons
  gains_and_value_curve.parquet   test-month gains curve, used for the "how many to contact" tool
  model_summary.json              headline model numbers
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

HERE = Path(__file__).resolve().parent


def find(name):
    """Find a data file whether the repo keeps its folders (app/demo_data/...) or was uploaded flat."""
    for folder in (HERE / "data", HERE / "demo_data", HERE, HERE / "app" / "data", HERE / "app" / "demo_data", HERE.parent / "demo_data"):
        if (folder / name).exists():
            return folder / name
    hits = sorted(HERE.rglob(name)) or sorted(HERE.parent.rglob(name))
    if hits:
        return hits[0]
    st.error(f"Data file **{name}** was not found in the repository. Upload it next to app.py or into a demo_data folder.")
    st.stop()


REAL = any(p.exists() for p in (HERE / "data" / "retention_list_may2016.parquet", HERE / "app" / "data" / "retention_list_may2016.parquet"))
LIST_FILE = "retention_list_may2016.parquet" if REAL else "retention_list_demo.parquet"
st.set_page_config(page_title="Retention desk | Santander churn model", layout="wide")


@st.cache_data
def load():
    lst = pd.read_parquet(find(LIST_FILE))
    lst["customer_id"] = lst.customer_id.astype(str)
    gains = pd.read_parquet(find("gains_and_value_curve.parquet"))
    summary = json.loads(find("model_summary.json").read_text())
    return lst, gains, summary


lst, gains, summary = load()

st.title("Retention desk")
st.caption(
    "Churn risk for Santander customers (May 2016 snapshot). Churn = holds products today, gone or holding "
    "zero products within 3 months. Model: LightGBM trained on Jul-Oct 2015, tested on Feb 2016."
)

if not REAL:
    st.info("**Demo mode:** the customers in this list are synthetic (invented) so that no real bank data is published. "
            "Model results, the gains curve and the economics come from the real model tested on Feb 2016.")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Customers scored", f"{summary['customers_scored']:,.0f}")
c2.metric("Test AUC (Feb 2016)", f"{summary['test_auc']:.2f}")
c3.metric("Churners in top 10% of list", f"{summary['recall_top10']:.0%}")
c4.metric("Lift in top 10%", f"{summary['lift_top10']:.1f}x")

tab_list, tab_customer, tab_value = st.tabs(["This month's list", "Look up a customer", "How many should we contact?"])

with tab_list:
    left, right = st.columns([1, 3])
    with left:
        bands = st.multiselect("Risk band", sorted(lst.risk_band.unique()), default=sorted(lst.risk_band.unique())[:2])
        segments = st.multiselect("Segment", sorted(lst.segment.astype(str).unique()), default=sorted(lst.segment.astype(str).unique()))
        max_products = st.slider("Maximum products held", 1, int(lst.n_products.max()), int(lst.n_products.max()))
        n_show = st.number_input("Rows to show", 10, 5000, 200, step=50)
    view = lst[lst.risk_band.isin(bands) & lst.segment.astype(str).isin(segments) & (lst.n_products <= max_products)]
    with right:
        st.write(f"**{len(view):,} customers** match. Expected churners among them: **{view.churn_probability.sum():,.0f}**")
        show = view.sort_values("risk_rank").head(int(n_show))[
            ["risk_rank", "customer_id", "churn_probability", "risk_band", "top_reasons", "n_products", "tenure_months", "age", "segment"]
        ]
        st.dataframe(show.style.format({"churn_probability": "{:.1%}"}), use_container_width=True, hide_index=True)
        st.download_button("Download this list (CSV)", show.to_csv(index=False), "retention_list.csv", "text/csv")

with tab_customer:
    cid = st.text_input("Customer ID", value=lst.sort_values("risk_rank").customer_id.iloc[0])
    row = lst[lst.customer_id == cid.strip()]
    if row.empty:
        st.info("This customer is not in the top 20,000 by risk, so they are low priority this month.")
    else:
        r = row.iloc[0]
        a, b, c = st.columns(3)
        a.metric("Churn probability (3 months)", f"{r.churn_probability:.1%}")
        b.metric("Risk rank", f"{int(r.risk_rank):,} of {summary['customers_scored']:,.0f}")
        c.metric("Risk band", r.risk_band)
        st.write("**Main reasons (SHAP):** " + r.top_reasons)
        st.write(
            f"Products held: {int(r.n_products)} | change over 6 months: {r.products_change_6m:+.0f} | "
            f"tenure: {r.tenure_months:.0f} months | age: {r.age:.0f} | segment: {r.segment}"
        )

with tab_value:
    st.write(
        "Set your own assumptions. The curve uses the **test month (Feb 2016)**: how many churners the model "
        "actually reached at each list size. The save rate is an assumption until a randomised retention test measures it."
    )
    a, b, c = st.columns(3)
    cost = a.slider("Cost per contact (EUR)", 1, 60, 5)
    save = b.slider("Save rate: share of contacted churners who stay", 0.02, 0.60, 0.25, step=0.01)
    value = c.slider("12-month margin of a saved customer (EUR)", 50, 1500, 600, step=25)
    n_test = summary["test_customers"]
    churners_total = summary["test_churners"]
    k = gains.pct_contacted / 100 * n_test
    reached = gains.pct_churners_reached / 100 * churners_total
    net = reached * save * value - k * cost
    best = int(np.argmax(net.values))
    st.metric("Best list size", f"{gains.pct_contacted.iloc[best]:.1f}% of customers (about {k.iloc[best]:,.0f})",
              help="Maximises net value under your assumptions")
    st.metric("Net value per month at that size", f"EUR {net.iloc[best]:,.0f}")
    chart = pd.DataFrame({"% of customers contacted": gains.pct_contacted, "net value (EUR)": net}).query("`% of customers contacted` <= 20")
    st.line_chart(chart, x="% of customers contacted", y="net value (EUR)")

st.caption("Portfolio project by Ashok Kanchuboina. Data: Santander Product Recommendation (Kaggle), anonymised. Not financial advice.")
