import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px


st.set_page_config(
    page_title="Airbnb London - Prediction Monitoring",
    layout="wide"
)

st.title("Airbnb London - Prediction Monitoring")
st.markdown("Comparison of baseline and current prediction distributions")

col1, col2 = st.columns(2)

with col1:
    baseline_file = st.file_uploader("Upload baseline predictions", type="csv")

with col2:
    current_file = st.file_uploader("Upload current predictions", type="csv")

if baseline_file is None or current_file is None:
    st.info("Upload both CSV files to start the analysis")
    st.stop()

baseline = pd.read_csv(baseline_file)
current = pd.read_csv(current_file)

for name, df in [("Baseline", baseline), ("Current", current)]:
    if "prediction" not in df.columns:
        st.error(f"{name}: missing prediction column")
        st.stop()

    if (
        df.empty
        or not pd.api.types.is_numeric_dtype(df["prediction"])
        or not np.isfinite(df["prediction"]).all()
    ):
        st.error(f"{name}: invalid prediction values.")
        st.stop()

df = pd.concat([baseline.assign(sample="Baseline"), current.assign(sample="Current")
               ], ignore_index=True)

st.header("Overview")

col1, col2, col3 = st.columns(3)

col1.metric("Number of listings", f"{len(current):,}", delta=f"{len(current) - len(baseline):+,}")

col2.metric("Mean predicted price", f"GBP {current['prediction'].mean():,.2f}",
    delta=f"GBP {current['prediction'].mean() - baseline['prediction'].mean():+,.2f}",
    delta_color="off"
)

col3.metric("Median predicted price", f"GBP {current['prediction'].median():,.2f}",
    delta=f"GBP {current['prediction'].median() - baseline['prediction'].median():+,.2f}",
    delta_color="off"
)

st.header("Descriptive Statistics")

stats = pd.DataFrame({
    "Baseline": baseline["prediction"].describe(percentiles=[0.05, 0.25, 0.5, 0.75, 0.95]),
    "Current": current["prediction"].describe(percentiles=[0.05, 0.25, 0.5, 0.75, 0.95])
})

stats["Change (%)"] = (stats["Current"] / stats["Baseline"].replace(0, np.nan) - 1) * 100

st.dataframe(stats.round(2))

st.header("Prediction Distribution")

fig_hist = px.histogram(df, x="prediction", color="sample", histnorm="probability density",
                        barmode="overlay", opacity=0.6, nbins=50, labels={
                            "prediction": "Predicted price (GBP)",
                            "sample": "Sample"
                        })

st.plotly_chart(fig_hist)

st.header("Prediction Boxplot")

fig_box = px.box(df, x="prediction", y="sample", color="sample", labels={
    "prediction": "Predicted price (GBP)",
    "sample": "Sample"
})

st.plotly_chart(fig_box)