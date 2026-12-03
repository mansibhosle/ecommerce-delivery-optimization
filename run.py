from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import mean_absolute_error, accuracy_score, f1_score, roc_auc_score
from xgboost import XGBClassifier, XGBRegressor
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parent
FEATURES=["distance_km","warehouse_load","weather_delay","promised_days","x","y"]

def generate(n=1000):
    rng=np.random.default_rng(42)
    df=pd.DataFrame({"order_id":np.arange(n),"order_date":pd.date_range("2025-01-01",periods=n,freq="h"),
        "distance_km":rng.uniform(10,800,n),"warehouse_load":rng.uniform(0,1,n),
        "weather_delay":rng.binomial(1,.2,n),"promised_days":rng.integers(2,7,n),
        "x":rng.uniform(0,100,n),"y":rng.uniform(0,100,n)})
    df["actual_days"]=(.7+.004*df.distance_km+1.5*df.warehouse_load+1.1*df.weather_delay+rng.normal(0,.45,n)).clip(lower=.2)
    df["late"]=(df.actual_days>df.promised_days).astype(int)
    return df

def fit_predict(df):
    df=df.sort_values("order_date").reset_index(drop=True)
    split=int(len(df)*.8)
    train,test=df.iloc[:split],df.iloc[split:].copy()
    reg=XGBRegressor(n_estimators=100,max_depth=3,random_state=42,n_jobs=1)
    clf=XGBClassifier(n_estimators=100,max_depth=3,random_state=42,n_jobs=1,eval_metric="logloss")
    reg.fit(train[FEATURES],train.actual_days)
    clf.fit(train[FEATURES],train.late)
    test["predicted_days"]=reg.predict(test[FEATURES]).clip(min=0)
    test["late_probability"]=clf.predict_proba(test[FEATURES])[:,1]
    test["predicted_late"]=(test.late_probability>=.5).astype(int)
    km=KMeans(n_clusters=4,n_init=10,random_state=42).fit(train[["x","y"]])
    test["cluster"]=km.predict(test[["x","y"]])
    metrics={"mae_days":float(mean_absolute_error(test.actual_days,test.predicted_days)),
       "accuracy":float(accuracy_score(test.late,test.predicted_late)),
       "f1":float(f1_score(test.late,test.predicted_late,zero_division=0)),
       "roc_auc":float(roc_auc_score(test.late,test.late_probability)) if test.late.nunique()==2 else None,
       "holdout_orders":len(test)}
    return test,metrics

def main():
    data=ROOT/"data";assets=ROOT/"assets"
    data.mkdir(exist_ok=True);assets.mkdir(exist_ok=True)
    df=generate();df.to_csv(data/"synthetic_orders.csv",index=False)
    out,m=fit_predict(df)
    out.to_csv(data/"predictions.csv",index=False)
    (data/"metrics.json").write_text(json.dumps(m,indent=2))
    fig,ax=plt.subplots(figsize=(8,5))
    ax.scatter(out.actual_days,out.predicted_days,alpha=.6)
    lo=min(out.actual_days.min(),out.predicted_days.min())
    hi=max(out.actual_days.max(),out.predicted_days.max())
    ax.plot([lo,hi],[lo,hi],linestyle="--",label="Perfect prediction")
    ax.set(xlabel="Actual days",ylabel="Predicted days",title="Synthetic holdout | ETA estimation")
    ax.legend();fig.tight_layout();fig.savefig(assets/"eta-preview.png",dpi=160);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,5))
    for cluster,g in out.groupby("cluster"):
        ax.scatter(g.x,g.y,label=f"Cluster {cluster}")
    ax.set(title="Synthetic delivery geography | K-Means",xlabel="X coordinate",ylabel="Y coordinate")
    ax.legend();fig.tight_layout();fig.savefig(assets/"cluster-preview.png",dpi=160);plt.close(fig)
    print(json.dumps(m,indent=2))
if __name__=="__main__": main()
