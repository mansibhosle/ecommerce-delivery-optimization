from pathlib import Path
import json
import pandas as pd
import streamlit as st
root=Path(__file__).resolve().parent
st.set_page_config(page_title="Delivery Intelligence",layout="wide")
st.title("E-Commerce Delivery Intelligence")
st.caption("Synthetic portfolio demonstration | not original benchmark results")
if not (root/"data/metrics.json").exists():
    from run import main
    with st.spinner("Generating synthetic demonstration data"):
        main()
m=json.loads((root/"data/metrics.json").read_text())
df=pd.read_csv(root/"data/predictions.csv")
a,b,c,d=st.columns(4)
a.metric("Holdout orders",m["holdout_orders"])
b.metric("ETA MAE",f"{m['mae_days']:.2f} days")
c.metric("Late prediction accuracy",f"{m['accuracy']:.1%}")
d.metric("F1 score",f"{m['f1']:.2f}")
st.subheader("ETA estimation")
st.scatter_chart(df,x="actual_days",y="predicted_days")
st.subheader("Geographic segments")
df["segment"]=df.cluster.astype(str)
st.scatter_chart(df,x="x",y="y",color="segment")
threshold=st.slider("Late-risk threshold",0.0,1.0,.5)
risk=df[df.late_probability>=threshold].sort_values("late_probability",ascending=False)
st.subheader("Orders to review")
st.dataframe(risk,use_container_width=True)
st.download_button("Download risk report",risk.to_csv(index=False),"risk_report.csv")
